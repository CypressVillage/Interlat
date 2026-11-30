"""Collect rule-aware Sender plans and aligned plan/prefill states for Step 0.

Uses batched incremental decoding without retaining all-layer generation outputs.
Decoding is greedy, with no quality filter.
"""
import argparse
import json
import time
from pathlib import Path

from configs.config import config_for_parser, load_config
from utils.hashing import sha256_file, write_json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


RULES_PATH = Path(__file__).with_name('alfworld_inst.txt').resolve()
MAX_PLAN_TOKENS = 512


def sender_prompt(task, rules):
    rules = rules.rstrip('\n')
    return (
        f'<|im_start|>user\n{rules}\n\n'
        'The instructions above describe how the executing agent interacts with the environment. '
        'You are the planner: provide one concise overall plan using the legal action templates. '
        'Do not output a single-turn Thought/Action response or invent environment feedback.\n\n'
        f'Task goal and initial observation:\n{task}\n'
        '<|im_end|>\n<|im_start|>assistant\n'
    )


@torch.no_grad()
def collect_batch(model, tok, prompts, cap):
    inputs = tok(prompts, padding=True, return_tensors='pt').to(model.device)
    ids, mask = inputs.input_ids, inputs.attention_mask
    prompt_ids = [row[valid.bool()].tolist() for row, valid in zip(ids, mask)]
    tokens = [[] for _ in prompts]
    states = [[] for _ in prompts]
    done = [False] * len(prompts)
    past = None
    for step in range(cap):
        pos = mask.long().cumsum(-1)-1
        pos.masked_fill_(mask == 0, 0)
        if past is not None:
            pos = pos[:, -1:]
        out = model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                          past_key_values=past, use_cache=True, return_dict=True)
        if step == 0:
            prefill = [row[valid.bool()].cpu() for row, valid in zip(out.last_hidden_state, mask)]
        h = out.last_hidden_state[:, -1]
        greedy_ids = model.lm_head(h).argmax(dim=-1).tolist()
        next_ids = []
        for i, greedy_id in enumerate(greedy_ids):
            t = tok.eos_token_id if done[i] else greedy_id
            next_ids.append(t)
            if not done[i]:
                tokens[i].append(t)
                states[i].append(h[i].cpu())
                done[i] = t == tok.eos_token_id
        if all(done):
            break
        past = out.past_key_values
        ids = torch.tensor(next_ids, device=model.device)[:, None]
        mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    return [(ts, torch.stack(hs), ps, pids)
            for ts, hs, ps, pids in zip(tokens, states, prefill, prompt_ids)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    experiment = config_for_parser(ap, argv)
    ap.add_argument('--split', choices=('train', 'eval'), default='train', help='train: configured fit/selection inputs and train_latents; eval: configured eval_tasks input and eval_latents')
    ap.add_argument('--data', nargs='+', help='override the input paths selected by --split')
    ap.add_argument('--out-dir', help='override the cache directory selected by --split')
    ap.add_argument('--batch-size', type=int, default=experiment['data']['collection']['batch_size'])
    ap.add_argument('--max-new-tokens', type=int, default=experiment['data']['collection']['max_new_tokens'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    if not 1 <= a.max_new_tokens <= MAX_PLAN_TOKENS:
        ap.error(f'--max-new-tokens must be between 1 and {MAX_PLAN_TOKENS}')
    if a.data is None:
        a.data = ([str(Path(experiment['data']['split']['output_dir']) / name)
                   for name in ('fit.jsonl', 'selection.jsonl')]
                  if a.split == 'train' else [experiment['data']['eval_tasks']['output_path']])
    if a.out_dir is None:
        a.out_dir = experiment['data']['collection']['train_latents' if a.split == 'train' else 'eval_latents']
    return a


def main():
    a = parse_args()
    experiment = load_config(a.config)
    model_config = experiment['model']['sender']
    MODEL, REVISION = model_config['name_or_path'], model_config['revision']
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for p in a.data for line in Path(p).read_text().splitlines()]
    if a.limit:
        rows = rows[:a.limit]
    assert len({r['id'] for r in rows}) == len(rows)
    rules = RULES_PATH.read_text(encoding='utf-8')
    config = {'model': MODEL, 'revision': REVISION, 'do_sample': False, 'num_beams': 1,
              'max_new_tokens': a.max_new_tokens, 'batch_size': a.batch_size,
              'rules': {'path': str(RULES_PATH), 'sha256': sha256_file(RULES_PATH), 'text': rules},
              'prompt_template': sender_prompt('{sender_task}', rules),
              'attention': model_config['attention'], 'dtype': model_config['dtype'],
              'experiment': {'settings': experiment, 'arguments': vars(a)},
              'data': {p: sha256_file(p) for p in a.data},
              'latent': 'last layer immediately BEFORE predicting each token; includes EOS; no truncation',
              'prefill': 'last layer for every prompt token, in order, with left padding removed',
              'limit': a.limit}
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text()) != config:
            raise ValueError(f'Sender cache configuration differs; choose a new --out-dir: {out}')
    else:
        if any(out.iterdir()):
            raise ValueError(f'cannot initialize Sender cache in nonempty directory: {out}')
        write_json(str(out/'config.json'), config)
    prefill_dir = out/'prefill'
    prefill_dir.mkdir(exist_ok=True)
    pending = []
    for r in rows:
        p = out/(r['id']+'.json')
        if p.exists():
            meta = json.loads(p.read_text())
            if (sha256_file(out/(r['id']+'.pt')) != meta['sha256']
                    or sha256_file(prefill_dir/(r['id']+'.pt')) != meta['prefill']['sha256']):
                raise ValueError(f"Sender cache checksum mismatch: {r['id']}")
        else:
            pending.append(r)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side='left')
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
            torch_dtype=getattr(torch, model_config['dtype']), attn_implementation=model_config['attention']).cuda().eval()
    model.requires_grad_(False)
    start = time.time()
    for j in range(0, len(pending), a.batch_size):
        chunk = pending[j:j+a.batch_size]
        prompts = [sender_prompt(r['sender_task'], rules) for r in chunk]
        results = collect_batch(model, tok, prompts, a.max_new_tokens)
        for r, prompt, (ids, h, prefill, prompt_ids) in zip(chunk, prompts, results):
            tensor_path = out/(r['id']+'.pt')
            prefill_path = prefill_dir/tensor_path.name
            torch.save(h, tensor_path)
            torch.save(prefill, prefill_path)
            meta = {'id': r['id'], 'token_ids': ids, 'text': tok.decode(ids, skip_special_tokens=True),
                     'ended_eos': ids[-1] == tok.eos_token_id, 'shape': list(h.shape),
                     'sha256': sha256_file(str(tensor_path)), 'split': r['split'],
                     'prompt': prompt, 'prompt_token_ids': prompt_ids,
                     'prefill': {'path': str(prefill_path.relative_to(out)), 'shape': list(prefill.shape),
                                 'sha256': sha256_file(prefill_path)}}
            write_json(str(out/(r['id']+'.json')), meta)
        print(json.dumps({'completed': j+len(chunk), 'pending_at_start': len(pending),
              'elapsed_s': time.time()-start, 'lengths': [len(x[0]) for x in results],
              'ids': [r['id'] for r in chunk]}), flush=True)
    metas = [json.loads((out/(r['id']+'.json')).read_text()) for r in rows]
    write_json(str(out/'summary.json'), {'count': len(metas),
        'tokens': sum(len(m['token_ids']) for m in metas),
        'capped': sum(not m['ended_eos'] for m in metas), 'elapsed_this_run_s': time.time()-start})


if __name__ == '__main__':
    main()
