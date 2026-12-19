"""Paired greedy generation; per-question timings exclude scoring and network transit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import string
import time

import torch

from .cache import Bridge
from .channel import serialize, deserialize
from .data import load, digest
from .separation import swap_evidence


def score(prediction, answer):
    def normalize(text):
        text = text.lower().translate(str.maketrans('', '', string.punctuation))
        return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())
    pred, gold = normalize(prediction), normalize(answer)
    special = ('yes', 'no', 'noanswer')
    if pred != gold and (pred in special or gold in special):
        return 0, 0.
    p, g = pred.split(), gold.split()
    overlap = sum((Counter(p) & Counter(g)).values())
    return int(pred == gold), 2 * overlap / (len(p) + len(g)) if overlap else 0.


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('checkpoint', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--split', choices=('dev', 'validation'), default='dev')
    cli.add_argument('--count', type=int, default=100)
    cli.add_argument('--extra',choices=['local','swap_evidence'])
    args = cli.parse_args()
    if args.count < 2:
        cli.error('Mismatch requires at least two examples')
    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    cfg = state['meta']['config']
    if digest(Path(cfg['reference'])) != state['meta']['reference_sha256']:
        raise ValueError('Changed split reference')
    rows = load(cfg['data'], args.split, args.count, cfg['reference'])
    net = Bridge(cfg)
    net.translator.load_state_dict(state['model'])
    evaluate_pairs(net, rows, cfg, args.output, state['step'], args.extra)


@torch.no_grad()
def evaluate_pairs(net, rows, cfg, output, step, extra=None):
    if len(rows) < 2:
        raise ValueError('Mismatch requires at least two examples')
    net.eval()
    modes = ('none', 'matched', 'zero', 'mismatch')
    if extra:
        modes += (extra,)
    results = {mode: [] for mode in modes}
    # Cyclic shift, retaining only one other sender payload in memory.
    previous = serialize(net.encode(rows[-1][0]))
    with output.open('x') as out:
        for i, (row, gold) in enumerate(rows):
            start = clock()
            message = net.encode(row)
            payload = serialize(message)
            elapsed = clock() - start
            if i == 0:
                print('step', step, 'shape', list(message.shape), 'bytes', len(payload))
                torch.testing.assert_close(deserialize(payload, message.shape, net.device, message.dtype),
                                           message, rtol=0, atol=0)
            messages = [None, payload, bytes(len(payload)), previous]
            if extra == 'local':
                messages.append(bytes(len(payload)))
            elif extra == 'swap_evidence':
                messages.append(serialize(net.encode(swap_evidence(row,rows[i-1][0]))))
            for mode, raw in zip(modes, messages, strict=True):
                start = clock()
                received = None if raw is None else deserialize(raw, message.shape, net.device, message.dtype)
                if mode == 'local':
                    hook = net.translator.cross.register_forward_hook(lambda m,a,o:(torch.zeros_like(o[0]),None))
                    try:
                        pred, capped = net.answer(row, received, cfg['max_tokens'])
                    finally:
                        hook.remove()
                else:
                    pred, capped = net.answer(row, received, cfg['max_tokens'])
                seconds = clock() - start
                em, f1 = score(pred, gold)
                source = rows[i-1][0]['id'] if mode in ('mismatch','swap_evidence') else row['id']
                record = dict(id=row['id'], mode=mode, source=source if raw else None,
                              em=em, f1=f1, capped=capped, bytes=len(raw) if raw else 0,
                              receiver_s=seconds, prediction=pred,
                              sender_s=elapsed if mode == 'matched' else None)
                print(json.dumps(record), file=out, flush=True)
                results[mode].append(record)
            previous = payload
    summary = {mode: {k: statistics.mean(r[k] for r in records) for k in
                     ('em', 'f1', 'capped', 'bytes', 'receiver_s')}
               for mode, records in results.items()}
    summary['matched']['sender_s'] = statistics.mean(r['sender_s'] for r in results['matched'])
    print(summary, flush=True)
    return summary


if __name__ == '__main__':
    main()
