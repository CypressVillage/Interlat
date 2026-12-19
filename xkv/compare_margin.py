"""Paired dev checks for the D/F runs; F1 in points, CE in nats/token."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import load
from .evaluate import score


def inspect(folder):
    meta = json.loads((folder/'run.json').read_text())
    cfg = meta['config']
    log = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
    steps = [r for r in log if 'batch_loss' in r]
    assert [r['step'] for r in steps] == list(range(1,meta['steps']+1))
    assert sum(r['count'] for r in steps)==cfg['train_count']*cfg['epochs']
    best = min((r for r in log if 'dev' in r and r['step']),key=lambda r:r['dev'])
    print(folder.name,'best',best,'training hours',sum(r['seconds'] for r in steps)/3600)
    if 'separation' in cfg:
        for group in (steps[:10],steps[-10:]):
            print('steps',group[0]['step'],group[-1]['step'],{k:round(np.mean([r[k] for r in group]),5)
                  for k in ('matched_ce','swapped_ce','hinge','active_fraction')})
    modes = ('none','matched','zero','mismatch','swap_evidence')
    groups = {k:[] for k in modes}
    for name in ('dev','swap'):
        for r in map(json.loads,(folder/f"{name}-{best['step']}.jsonl").read_text().splitlines()):
            groups[r['mode']].append(r)
    data = load(cfg['data'],'dev',cfg['paired_dev_count'],cfg['reference'])
    results = {}
    for mode, rows in groups.items():
        for i, (r,(row,gold)) in enumerate(zip(rows,data,strict=True)):
            assert r['id']==row['id'] and score(r['prediction'],gold)==(r['em'],r['f1'])
            if mode in ('mismatch','swap_evidence'):
                assert r['source']==data[i-1][0]['id']!=r['id']
        results[mode] = np.array([r['f1'] for r in rows])*100
        print(mode,round(results[mode].mean(),3),'EM',sum(r['em'] for r in rows),
              'same',sum(r['prediction']==s['prediction'] for r,s in zip(rows,groups['matched'])),
              'capped',sum(r['capped'] for r in rows))
    for field in ('matched_ce','swapped_ce'):
        print(field,np.mean([r[field] for r in groups['swap_evidence']]))
    for mode in ('zero','mismatch','swap_evidence'):
        diff = results['matched']-results[mode]
        results['gap_'+mode] = diff
        interval('matched minus '+mode,diff)
    return cfg,results


def interval(label,delta):
    draws = np.random.default_rng(0).choice(delta,(10000,len(delta))).mean(axis=1)
    print(label,round(delta.mean(),3),'95% CI',np.percentile(draws,[2.5,97.5]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('control',type=Path)
    cli.add_argument('margin',type=Path)
    args = cli.parse_args()
    d,a = inspect(args.control)
    f,b = inspect(args.margin)
    assert f.pop('separation') and d==f
    for key in a:
        interval('F minus D '+key,b[key]-a[key])
