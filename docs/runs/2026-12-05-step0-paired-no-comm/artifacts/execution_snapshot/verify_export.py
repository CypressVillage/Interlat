"""Read-only validation of the selected adapter versus the actual exported model."""
import gc
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.config import load_config
from train.train_step0_receiver import load_splits, expert_turns, encode_turn, answer_logits
from utils.hashing import write_json

root = Path('data/runs/step0_a100_20261203')
run = root / 'receiver_train/full_seed0'
config = load_config('configs/step0_a100_20261203.yaml')
mc = config['model']['receiver']
tokenizer = AutoTokenizer.from_pretrained(mc['name_or_path'], revision=mc['revision'], local_files_only=True)
splits, files = load_splits(config)
examples = list(expert_turns(splits['selection']))
_, capacity = torch.cuda.mem_get_info()
torch.cuda.set_per_process_memory_fraction(28 * 2**30 / capacity)


@torch.inference_mode()
def measure(base):
    total, count, probes = 0.0, 0, []
    for index, example in enumerate(examples):
        encoded = encode_turn(tokenizer, example, base.config.max_position_embeddings)
        logits, targets = answer_logits(base, encoded, base.device)
        logprobs = logits.log_softmax(-1)
        values = logprobs.gather(1, targets[:, None]).squeeze(1)
        total -= values.sum().item()
        count += targets.numel()
        if index < 2:
            probes.append((logprobs.cpu(), targets.cpu(), example[0], example[1]))
        if (index + 1) % 250 == 0:
            print('validated', index + 1, '/', len(examples), flush=True)
    return {'nll': total / count, 'answer_tokens': count, 'expert_turns': len(examples)}, probes


base = AutoModelForCausalLM.from_pretrained(mc['name_or_path'], revision=mc['revision'],
    local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda'})
adapted = PeftModel.from_pretrained(base, run / 'best_adapter', is_trainable=False).eval()
before, references = measure(adapted.get_base_model())
print('Selected adapter:', before, flush=True)
del adapted, base
gc.collect()
torch.cuda.empty_cache()

exported = AutoModelForCausalLM.from_pretrained(run / 'receiver_step0_frozen', local_files_only=True,
    torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda'}).eval()
after, probes = measure(exported)
checks = []
for (left, targets, sample_id, turn), (right, other_targets, other_id, other_turn) in zip(references, probes):
    assert (sample_id, turn) == (other_id, other_turn)
    assert torch.equal(targets, other_targets)
    errors = (left - right).abs()
    target_errors = errors.gather(1, targets[:, None])
    checks.append(dict(id=sample_id, turn=turn, answer_tokens=len(targets),
        all_vocab_max_abs_logprob_error=errors.max().item(),
        all_vocab_mean_abs_logprob_error=errors.mean().item(),
        target_token_max_abs_logprob_error=target_errors.max().item(),
        target_token_mean_abs_logprob_error=target_errors.mean().item(),
        argmax_changes=int((left.argmax(-1) != right.argmax(-1)).sum()),
        mean_kl_before_after=(left.exp() * (left - right)).sum(-1).mean().item()))

original = json.loads((run / 'complete.json').read_text())
result = dict(scope='internal selection only; actual serialized BF16 export, same GPU and inputs',
    data=files, selected_adapter=before, serialized_export=after,
    nll_difference=after['nll'] - before['nll'],
    selected_nll_reproduction_error=before['nll'] - original['best_selection_nll'],
    probes=checks, acceptance='descriptive diagnostics; no retrospectively selected pass threshold')
write_json(run / 'export_diagnostics.json', result)
print(json.dumps(result, indent=2), flush=True)
