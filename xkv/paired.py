"""Audit the evaluation pairing and bootstrap matched-minus-control F1 in points."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import load
from .evaluate import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--split', choices=('dev', 'validation'), default='dev')
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--public-protocol', choices=('native','project'))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    examples = load(cfg['data'], args.split, args.count, cfg['reference'])
    if args.public_protocol:
        if args.split != 'dev' or args.count != 100 or 'public_weights' not in cfg:
            parser.error('Public weights require the fixed development probe')
        from .public_eval import examples as public_examples
        examples = public_examples(cfg, Path(cfg['public_weights']).parent, args.public_protocol=='native')
    modes = ('none', 'matched', 'zero', 'mismatch')
    records = {}
    for line in args.results.read_text().splitlines():
        r = json.loads(line)
        key = (r['id'], r['mode'])
        if key in records or r['mode'] not in modes:
            raise ValueError(key)
        records[key] = r
    if len(records) != len(examples) * len(modes) or len(examples) < 2:
        raise ValueError('Unexpected record count')
    groups = {mode: [] for mode in modes}
    for i, (row, gold) in enumerate(examples):
        for mode in modes:
            r = records[row['id'], mode]
            source = examples[i-1][0]['id'] if mode == 'mismatch' else row['id']
            if r['source'] != (None if mode == 'none' else source):
                raise ValueError('Invalid source mapping')
            if score(r['prediction'], gold) != (r['em'], r['f1']):
                raise ValueError('Score mismatch')
            groups[mode].append(r)
    for mode, group in groups.items():
        print(mode, len(group), 'F1', round(100*np.mean([r['f1'] for r in group]),3),
              'EM count', sum(r['em'] for r in group), 'capped', sum(r['capped'] for r in group))
    for mode in ('none', 'zero', 'mismatch'):
        pairs = list(zip(groups['matched'], groups[mode]))
        delta = np.array([a['f1'] - b['f1'] for a, b in pairs]) * 100
        rng = np.random.default_rng(0)
        samples = np.concatenate([rng.choice(delta, (100, len(delta))).mean(1)
                                  for _ in range(100)])
        print(mode, 'same answers', sum(a['prediction'] == b['prediction'] for a, b in pairs),
              'F1 difference', delta.mean(), '95% CI', np.percentile(samples, [2.5, 97.5]))


if __name__ == '__main__':
    main()
