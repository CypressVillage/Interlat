"""Train the Step 0 Receiver on its own expert turns, without communication."""
import argparse
import importlib.metadata
from itertools import islice
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from huggingface_hub import save_torch_model
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.config import CODE_ROOT, load_config
from data_collection.receiver_prompt import PROMPT_VERSION, STEP0_NO_COMM, require_no_plan
from utils.hashing import sha256_file, write_json


def load_splits(config):
    root = Path(config['data']['split']['output_dir'])
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    split_path = root / manifest['game_file_split']['path']
    if manifest['split_unit'] != 'game_file' or sha256_file(split_path) != manifest['game_file_split']['sha256']:
        raise ValueError('expected verified game-level split')
    games_root = Path(config['data']['source']['alfworld_games']).resolve()
    if games_root != Path(manifest['games']).resolve():
        raise ValueError('prepared game root does not match Step 0 config')
    assignment = json.loads(split_path.read_text())
    paths = [manifest_path, split_path]
    observed_games, observed_ids = set(), set()
    splits = {}
    for name in ('fit', 'selection'):
        path = root / f'{name}.jsonl'
        paths.append(path)
        if sha256_file(path) != manifest['sha256'][name]:
            raise ValueError(f'{name}: prepared data checksum mismatch')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        games = {Path(r['game_file']).resolve().relative_to(games_root).as_posix() for r in rows}
        ids = {r['id'] for r in rows}
        if (not rows or len(rows) != manifest['counts'][name] or len(ids) != len(rows)
                or games != set(assignment[name]) or games & observed_games or ids & observed_ids):
            raise ValueError(f'{name}: split count, coverage or isolation check failed')
        observed_games.update(games)
        observed_ids.update(ids)
        for row in rows:
            if row['split'] != name or row.get('receiver_prompt_version') != PROMPT_VERSION:
                raise ValueError(f'{row["id"]}: expected corrected Step 0 input')
            require_no_plan(row['messages'])
        splits[name] = rows
    return splits, {str(path): sha256_file(path) for path in paths}


def expert_turns(rows):
    for row in rows:
        messages = row['messages']
        expected = ['system', 'user'] + ['assistant', 'user'] * ((len(messages) - 2) // 2) + ['assistant']
        if len(messages) < 3 or [m['role'] for m in messages] != expected:
            raise ValueError(f'{row["id"]}: expected alternating history ending with an assistant action')
        for turn in range(2, len(messages), 2):
            yield row['id'], turn, messages


def smoke_turns(rows):
    games = set()
    examples = []
    for row in rows:
        if row['game_file'] in games:
            continue
        games.add(row['game_file'])
        turns = iter(expert_turns([row]))
        first = next(turns)
        examples.append(next(turns, first) if examples else first)
        if len(examples) == 2:
            return examples
    raise ValueError('smoke requires at least two games in each data split')


def encode_turn(tokenizer, example, max_positions):
    trajectory, turn, messages = example
    prefix = tokenizer.apply_chat_template(messages[:turn], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages[:turn + 1], tokenize=True, add_generation_prompt=False)
    if not prefix or full[:len(prefix)] != prefix:
        raise ValueError(f'{trajectory} turn {turn}: training prefix differs from evaluation chat template')
    answer = full[len(prefix):]
    eos = tokenizer.eos_token_id
    if answer.count(eos) != 1 or answer[0] == eos:
        raise ValueError(f'{trajectory} turn {turn}: expected one nonempty assistant answer and EOS')
    # Supervise the current answer and its EOS; not history or template whitespace after EOS.
    end = len(prefix) + answer.index(eos) + 1
    if end > max_positions:
        raise ValueError(f'{trajectory} turn {turn}: context exceeds model limit ({end} > {max_positions})')
    return full[:end], len(prefix)


def answer_logits(base, encoded, device):
    ids, start = encoded
    input_ids = torch.tensor([ids], device=device)
    # Standard Qwen2 + ordinary LoRA: adapter layers already live inside the backbone.
    # Project only answer-prediction positions to avoid allocating logits for the prompt.
    hidden = base.model(input_ids=input_ids, use_cache=False).last_hidden_state
    logits = base.lm_head(hidden[0, start - 1:-1]).float()
    return logits, input_ids[0, start:]


def token_nll_sum(model, encoded, device):
    logits, targets = answer_logits(model.get_base_model(), encoded, device)
    return F.cross_entropy(logits, targets, reduction='sum')


def attach_lora(base, settings):
    if base.config.model_type != 'qwen2':
        raise ValueError('Step 0 trainer expects the Qwen2 causal LM architecture')
    base.requires_grad_(False)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM',
        r=settings['lora_rank'], lora_alpha=settings['lora_alpha'], lora_dropout=settings['lora_dropout'],
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], bias='none'))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any('.lora_' not in name for name in trainable):
        raise ValueError('only LoRA parameters may be trainable')
    return model, trainable


@torch.inference_mode()
def validate(model, examples, tokenizer, device):
    model.eval()
    total, tokens = 0.0, 0
    for example in examples:
        encoded = encode_turn(tokenizer, example, model.config.max_position_embeddings)
        total += token_nll_sum(model, encoded, device).item()
        tokens += len(encoded[0]) - encoded[1]
    score = total / tokens
    if not math.isfinite(score):
        raise RuntimeError('nonfinite selection NLL')
    return score, tokens


def lr_for_update(update, total_updates, warmup_updates, peak_lr):
    """Use a positive first update; the cosine endpoint is just after the final update."""
    if update <= warmup_updates:
        return peak_lr * update / warmup_updates
    progress = (update - warmup_updates - 1) / max(1, total_updates - warmup_updates)
    return peak_lr * 0.5 * (1 + math.cos(math.pi * progress))


def fit(model, trainable, tokenizer, fit_examples, selection_examples, settings, device, out):
    optimizer = torch.optim.AdamW(trainable.values(), lr=settings['learning_rate'], weight_decay=0.0)
    updates_per_epoch = math.ceil(len(fit_examples) / settings['accumulation_steps'])
    total_updates = updates_per_epoch * settings['epochs']
    warmup_updates = math.ceil(total_updates * settings['warmup_ratio'])
    selection_steps = {(updates_per_epoch + 1) // 2, updates_per_epoch}
    probe = next(p for name, p in trainable.items() if '.lora_B.' in name)
    initial_probe = probe.detach().clone()
    checkpoint = out / 'best_adapter'
    rng = random.Random(settings['seed'])
    best_score, best_epoch, best_update, update = math.inf, None, None, 0
    with (out / 'metrics.jsonl').open('x') as stream:
        def log(row):
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            stream.write(line + '\n')
            stream.flush()

        for epoch in range(1, settings['epochs'] + 1):
            model.train()
            queue = list(fit_examples)
            rng.shuffle(queue)
            turns = iter(queue)
            for epoch_update in range(1, updates_per_epoch + 1):
                group = list(islice(turns, settings['accumulation_steps']))
                encoded = [encode_turn(tokenizer, ex, model.config.max_position_embeddings) for ex in group]
                tokens = sum(len(ids) - start for ids, start in encoded)
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for entry in encoded:
                    loss = token_nll_sum(model, entry, device)
                    value = loss.detach().item()
                    if not math.isfinite(value):
                        raise RuntimeError('nonfinite training loss')
                    total += value
                    (loss / tokens).backward()
                torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
                lr = lr_for_update(update + 1, total_updates, warmup_updates, settings['learning_rate'])
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
                optimizer.step()
                update += 1
                if update == 1 and torch.equal(initial_probe, probe.detach()):
                    raise RuntimeError('LoRA probe did not change after the first optimizer update')
                log({'phase': 'fit', 'epoch': epoch, 'update': update, 'learning_rate': lr,
                     'answer_tokens': tokens, 'nll': total / tokens})
                if epoch_update in selection_steps:
                    score, count = validate(model, selection_examples, tokenizer, device)
                    # Keep each scheduled validation checkpoint, not only the latest best.
                    model.save_pretrained(out / f'adapter_update_{update:06d}', save_embedding_layers=False)
                    improved = score < best_score
                    if improved:
                        best_score, best_epoch, best_update = score, epoch, update
                        model.save_pretrained(checkpoint, save_embedding_layers=False)
                    log({'phase': 'selection', 'epoch': epoch, 'epoch_update': epoch_update,
                         'update': update, 'answer_tokens': count, 'nll': score, 'saved_best': improved})
                    model.train()
    return {'best_epoch': best_epoch, 'best_update': best_update, 'best_selection_nll': best_score,
            'optimizer_updates': update, 'warmup_updates': warmup_updates}


@torch.inference_mode()
def answer_logprobs(base, encoded):
    logits, _ = answer_logits(base, encoded, base.device)
    return logits.log_softmax(dim=-1).cpu()


def export_frozen(base, adapter_path, tokenizer, destination, examples):
    if len(examples) < 2:
        raise ValueError('merge verification requires two internal validation examples')
    examples = examples[:2]
    encoded = [encode_turn(tokenizer, ex, base.config.max_position_embeddings) for ex in examples]
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
    before = [answer_logprobs(model.get_base_model(), entry) for entry in encoded]
    merged = model.merge_and_unload(safe_merge=True)
    merged.eval().requires_grad_(False)
    checks = []
    for (sample_id, turn, _), entry, reference in zip(examples, encoded, before):
        after = answer_logprobs(merged, entry)
        if after.shape != reference.shape:
            raise RuntimeError(f'merge verification shape mismatch for {sample_id} turn {turn}')
        error = (after - reference).abs()
        maximum = error.max().item()
        if not math.isfinite(maximum):
            raise RuntimeError(f'nonfinite merge log-probability difference for {sample_id} turn {turn}')
        checks.append({'id': sample_id, 'turn': turn, 'answer_tokens': error.shape[0],
                       'max_abs_logprob_error': maximum, 'mean_abs_logprob_error': error.mean().item()})
    destination.mkdir(exist_ok=False)
    # This is a single, unwrapped model. Avoid HF's generic parallel unwrapping,
    # which imports DeepSpeed even though this trainer does not use it.
    merged.config.architectures = [type(merged).__name__]
    merged.config.torch_dtype = merged.dtype
    merged.config.save_pretrained(destination)
    merged.generation_config.save_pretrained(destination)
    save_torch_model(merged, destination, metadata={'format': 'pt'}, shared_tensors_to_discard=merged._tied_weights_keys)
    tokenizer.save_pretrained(destination)
    return {'scope': 'all vocabulary entries at answer prediction positions, including EOS',
            'max_abs_logprob_error': max(row['max_abs_logprob_error'] for row in checks),
            'samples': checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CODE_ROOT / 'configs' / 'step0.yaml')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-inputs', action='store_true', help='check split and tokenize smoke turns, no weights loaded')
    mode.add_argument('--smoke', action='store_true', help='two fit turns, two selection turns, one epoch')
    mode.add_argument('--full', action='store_true', help='train all prepared fit turns; run only after the smoke report')
    parser.add_argument('--out-dir', type=Path, help='required and must be new for training')
    parser.add_argument('--cuda-memory-limit-gib', type=float, default=0,
                        help='optional allocator limit on a shared GPU; 0 leaves it unchanged')
    args = parser.parse_args(argv)
    if not args.check_inputs and (args.out_dir is None or args.out_dir.exists()):
        parser.error('training requires a new --out-dir')
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error(f'CUDA-enabled PyTorch and a usable GPU are required (torch.version.cuda={torch.version.cuda})')
    if not math.isfinite(args.cuda_memory_limit_gib) or args.cuda_memory_limit_gib < 0:
        parser.error('CUDA memory limit must be finite and nonnegative')
    if not args.check_inputs and args.cuda_memory_limit_gib:
        _, total_memory = torch.cuda.mem_get_info()
        fraction = args.cuda_memory_limit_gib * 2**30 / total_memory
        if fraction > 1:
            parser.error('CUDA memory limit exceeds device capacity')
        torch.cuda.set_per_process_memory_fraction(fraction)
    config = load_config(args.config)
    if config['data'].get('receiver_prompt_mode') != STEP0_NO_COMM:
        parser.error('a Step 0 data config is required')
    mc = config['model']['receiver']
    name = 'Qwen/Qwen2.5-7B-Instruct'
    revision = 'a09a35458c702b33eeacc393d103063234e8bc28'
    if (mc['name_or_path'], mc['revision']) != (name, revision):
        parser.error('Step 0 requires the approved Receiver revision')
    settings = dict(config['receiver_training'])
    if min(settings['epochs'], settings['accumulation_steps'], settings['lora_rank']) < 1:
        parser.error('epochs, accumulation steps and LoRA rank must be positive')
    if not 0.03 <= settings['warmup_ratio'] <= 0.05:
        parser.error('Step 0 warmup_ratio must be between 0.03 and 0.05')
    splits, files = load_splits(config)
    examples = {name: list(expert_turns(rows)) for name, rows in splits.items()}
    if not args.full:
        settings.update(epochs=1, accumulation_steps=1)
        examples = {n: smoke_turns(rows) for n, rows in splits.items()}
    if len(examples['selection']) < 2:
        parser.error('Step 0 requires at least two internal validation examples')
    hf = {'revision': revision, 'local_files_only': True}
    tokenizer = AutoTokenizer.from_pretrained(name, **hf)
    if args.check_inputs:
        checks = {}
        for n, turns in examples.items():
            checks[n] = []
            for ex in turns:
                ids, start = encode_turn(tokenizer, ex, tokenizer.model_max_length)
                checks[n].append({'id': ex[0], 'turn': ex[1], 'masked_tokens': start, 'answer_tokens': len(ids) - start})
        print(json.dumps(checks, ensure_ascii=False))
        return
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(settings['seed'])
    device = 'cuda'

    def load_base(device_map=None):
        return AutoModelForCausalLM.from_pretrained(name, **hf, torch_dtype=getattr(torch, mc['dtype']),
            attn_implementation=mc['attention'], low_cpu_mem_usage=True, device_map=device_map)

    base = load_base({'': device})
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model, trainable = attach_lora(base, settings)
    write_json(out / 'run_manifest.json', {'mode': 'full' if args.full else 'smoke', 'settings': settings,
        'model': mc, 'device': torch.cuda.get_device_name(), 'torch_cuda': torch.version.cuda,
        'cuda_memory_limit_gib': args.cuda_memory_limit_gib,
        'versions': {p: importlib.metadata.version(p)
                     for p in ('torch', 'transformers', 'peft', 'tokenizers', 'huggingface-hub', 'safetensors')},
        'data': files, 'config_sha256': sha256_file(args.config), 'source_sha256': sha256_file(__file__),
        'examples': {n: len(turns) for n, turns in examples.items()},
        'smoke_ids': {n: [ex[0] for ex in turns] for n, turns in examples.items()} if args.smoke else None,
        'trainable_parameters': sum(p.numel() for p in trainable.values()),
        'objective': 'current assistant answer including EOS; token-weighted CE/NLL'})
    result = fit(model, trainable, tokenizer, examples['fit'], examples['selection'], settings, device, out)
    result['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
    del model, trainable, base
    torch.cuda.empty_cache()
    # Reload the pristine base and merge only the adapter selected on internal validation.
    destination = out / ('receiver_step0_frozen' if args.full else 'receiver_step0_smoke')
    result['merge_verification'] = export_frozen(load_base(), out / 'best_adapter', tokenizer, destination,
                                                 examples['selection'])
    result['merged_model'] = str(destination)
    write_json(out / 'complete.json', result)


if __name__ == '__main__':
    main()
