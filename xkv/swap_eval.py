"""Extra fixed-question, swapped-evidence control at a dev-CE selected checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from .cache import Bridge
from .channel import deserialize, serialize
from .data import digest, load
from .evaluate import score
from .separation import swap_evidence


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('run', type=Path)
    args = cli.parse_args()
    state = torch.load(args.run/'best.pt', weights_only=True, map_location='cpu')
    cfg = state['meta']['config']
    if digest(Path(cfg['reference'])) != state['meta']['reference_sha256']:
        raise ValueError('Split changed')
    rows = load(cfg['data'], 'dev', cfg['paired_dev_count'], cfg['reference'])
    net = Bridge(cfg)
    net.translator.load_state_dict(state['model'])
    step = state['step']
    saved = {r['id']:r for r in map(json.loads, (args.run/f'dev-{step}.jsonl').read_text().splitlines())
             if r['mode']=='matched'}
    result = []
    for i, (row, gold) in enumerate(rows):
        donor = rows[i-1][0]
        neg = swap_evidence(row, donor)
        if i < 3 and net.answer(row, net.encode(row), cfg['max_tokens'])[0] != saved[row['id']]['prediction']:
            raise ValueError('Reloaded checkpoint failed to replay')
        msg = net.encode(neg)
        received = deserialize(serialize(msg), msg.shape, net.device, msg.dtype)
        pred, capped = net.answer(row, received, cfg['max_tokens'])
        em, f1 = score(pred, gold)
        result.append(dict(id=row['id'], source=donor['id'], mode='swap_evidence', prediction=pred,
                           em=em, f1=f1, capped=capped, matched_ce=net.loss((row,gold)).item(),
                           swapped_ce=net.loss((neg,gold)).item()))
    with (args.run/f'swap-{step}.jsonl').open('x') as f:
        for r in result:
            print(json.dumps(r, allow_nan=False), file=f)
    print('step',step,'swap evidence',len(result),'complete')


if __name__ == '__main__':
    main()
