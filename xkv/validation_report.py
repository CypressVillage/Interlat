"""Validate every prediction against the reference split and report paired effects."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .data import digest, load
from .evaluate import score
from .public_eval import examples


def intervals(differences):
    # Discard rows with zero difference only after resampling (all 5,899 contribute).
    matrix = np.array(list(differences.values()), dtype=np.float64).T
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(100):
        idx = rng.integers(len(matrix), size=(100,len(matrix)))
        draws.append(matrix[idx].mean(1))
    bounds = np.percentile(np.concatenate(draws), [2.5,97.5], axis=0)
    return {k: [round(float(x),5) for x in (v.mean(), *bounds[:,i])]
            for i,(k,v) in enumerate(differences.items())}


def visibility(rows, raw, native):
    flags = []
    for row, gold in rows:
        rid = row['id']
        if native:
            ex = row['example']
            sender, receiver = ex.sharer_context, ex.receiver_context
            first = receiver.split('\n\n',1)[0]
            title = raw[rid]['context']['title']
            first_support = any(' '.join(ss).strip()==first for t,ss in
                zip(title,raw[rid]['context']['sentences']) if t in raw[rid]['supporting_facts']['title'])
        else:
            sender, receiver = ('\n\n'.join(t+'\n'+b for t,b in row[side]) for side in ('sender','receiver'))
            first = '\n'.join(row['receiver'][0])
            first_support = row['receiver'][0][0] in raw[rid]['supporting_facts']['title']
        pattern = re.compile(r'(?<!\w)'+re.escape(gold)+r'(?!\w)',re.I)
        flags.append([bool(pattern.search(text)) for text in (sender,receiver,first)]+[first_support])
    s,r,f,support = np.array(flags).T
    return dict(sender_only=s&~r,receiver_only=r&~s,both=s&r,neither=~s&~r,
                receiver_hit=r,first_hit=f,first_support=support)


def audit(path, rows, modes, size):
    group = {mode:[] for mode in modes}
    with path.open() as f:
        for i,(row,gold) in enumerate(rows):
            for mode in modes:
                x = json.loads(next(f))
                assert (x['id'],x['mode']) == (row['id'],mode)
                source = rows[i-1][0]['id'] if mode in ('mismatch','swap_evidence') else row['id']
                assert x['source']==(None if mode=='none' else source)
                assert x['bytes']==(0 if mode=='none' else size)
                assert score(x['prediction'],gold)==(x['em'],x['f1'])
                assert np.isfinite(x['receiver_s']) and x['receiver_s']>0
                if mode=='matched':
                    assert np.isfinite(x['sender_s']) and x['sender_s']>0
                group[mode].append(x)
        assert f.read()==''
    return group


def summarize(group, masks):
    f1 = {k:np.array([100*r['f1'] for r in v]) for k,v in group.items()}
    em = {k:np.array([r['em'] for r in v]) for k,v in group.items()}
    eq = {k:np.array([x['prediction']==y['prediction'] for x,y in zip(group['matched'],v)])
          for k,v in group.items()}
    gaps = {k:f1['matched']-v for k,v in f1.items() if k!='matched'}
    stats = dict(paired=intervals(gaps),modes={},subsets={})
    for k,v in group.items():
        stats['modes'][k] = dict(f1=round(f1[k].mean(),5),em=int(em[k].sum()),
            unchanged=int(eq[k].sum()),capped=sum(x['capped'] for x in v),
            rx_ms=round(np.mean([x['receiver_s'] for x in v])*1000,3),
            mean_words=round(np.mean([len(x['prediction'].split()) for x in v]),3))
    stats['tx_ms'] = round(np.mean([x['sender_s'] for x in group['matched']])*1000,3)
    for name, mask in masks.items():
        if not mask.any():
            stats['subsets'][name] = {'n':0}
            continue
        stats['subsets'][name] = dict(n=int(mask.sum()),em={k:int(x[mask].sum()) for k,x in em.items()},
              f1={k:round(x[mask].mean(),5) for k,x in f1.items()})
    return stats, dict(matched=f1['matched'], **gaps)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    root = args.folder.parent
    cfg = json.loads(Path('xkv/configs/llama.json').read_text())
    rows = load(cfg['data'],'validation',5899,cfg['reference'])
    ids = [row['id'] for row,_ in rows]
    assert len(set(ids))==5899
    pub = root/'kvloom-public'
    data = json.loads((pub/'validation-input.json').read_text())
    native = examples(cfg,pub,True,True)
    assert [r['id'] for r,_ in native]==ids
    masks = [visibility(selected,data['raw'],i==1) for i,selected in enumerate([rows,native])]
    seen = set(data['seen'])
    core = ['none','matched','zero','mismatch']
    report = dict(n=5899,upstream_eval_overlap=len(seen.intersection(ids)),runs={})
    scores = {}
    baselines = []
    for arm in ('llama-qwen-70763-s0','kvloom-d','kvloom-f','public/native','public/project'):
        public = arm.startswith('public/')
        independent = arm=='llama-qwen-70763-s0'
        protocol = arm=='public/native'
        path = args.folder/(arm+'.jsonl')
        modes = core if public else core+['local' if independent else 'swap_evidence']
        group = audit(path,rows,modes,114688 if independent else 688128)
        selected = masks[int(protocol)].copy()
        if public:
            selected['outside_upstream_eval'] = np.array([rid not in seen for rid in ids])
            weight = next(pub.glob('llama-3.2-3b-instruct__qwen3-0.6b__hotpotqa-bridge.pt'))
        else:
            weight = root/arm/'best.pt'
            state = torch.load(weight,weights_only=True,map_location='cpu')
            assert state['step']==277 and state['meta']['reference_sha256']==digest(Path(cfg['reference']))
            baselines.append([r['prediction'] for r in group['none']])
        stats,scores[arm] = summarize(group,selected)
        stats.update(file_sha256=digest(path),checkpoint_sha256=digest(weight))
        report['runs'][arm] = stats
        print(arm,stats['paired'],flush=True)
    assert baselines[0]==baselines[1]==baselines[2]
    report['margin_minus_ce'] = intervals({k:v-scores['kvloom-d'][k] for k,v in scores['kvloom-f'].items()})
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
