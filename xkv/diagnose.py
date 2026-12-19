"""Trace message sensitivity on dev with fixed receiver evidence, without training."""
import argparse
import json
from pathlib import Path
import re
import statistics

import torch

from .cache import Bridge
from .channel import serialize, deserialize
from .data import digest, load
from .evaluate import score
from .translator import pack, unpack


def relative(x, other):
    return ((other.float()-x.float()).norm() / x.float().norm().clamp_min(1e-12)).item()


def contains(row, side, answer):
    text = ' '.join(t+' '+b for t, b in row[side])
    return bool(re.search(r'(?<!\w)'+re.escape(answer)+r'(?!\w)', text, re.I))


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('checkpoint', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--count', type=int, default=100)
    args = cli.parse_args()
    if args.count < 2:
        cli.error('Need two or more dev examples')
    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    cfg = state['meta']['config']
    if state['meta']['reference_sha256'] != digest(Path(cfg['reference'])):
        raise ValueError('Split changed')
    rows = load(cfg['data'], 'dev', args.count, cfg['reference'])
    net = Bridge(cfg)
    tr = net.translator
    tr.load_state_dict(state['model'])
    tr.eval()
    tok = net.tokens[0]
    previous = net.encode(rows[-1][0])
    records = []
    with args.out.open('x') as f:
        for i, (row, gold) in enumerate(rows):
            source, _ = net.prefill(row, 'sender')
            target, last = net.prefill(row, 'receiver')
            s, r = unpack(source), unpack(target)
            y = net.ids(tok.encode(gold, add_special_tokens=False)+[tok.eos_token_id])
            x = torch.cat([last, y[:, :-1]], 1)
            with torch.autocast('cuda', torch.bfloat16):
                msg = tr.send(s)
                weights = ((tr.send.query @ s[0].transpose(-1,-2)) / s[0].size(-1)**.5).float().softmax(-1)
            msg = deserialize(serialize(msg), msg.shape, net.device)
            # Effective attention support as a fraction of the sequence (1 = uniform).
            support = (1 / (weights.square().sum(-1)*weights.size(-1))).mean().item()
            stats = dict(id=row['id'], source=rows[i-1][0]['id'], sender_hit=contains(row,'sender',gold),
                         receiver_hit=contains(row,'receiver',gold), support=support,
                         message_change=relative(msg,previous))
            for mode, message in [('matched',msg), ('mismatch',previous), ('zero',torch.zeros_like(msg))]:
                memory = []
                hook = tr.mix.register_forward_hook(lambda m, a, out: memory.append(out))
                try:
                    with torch.autocast('cuda', torch.bfloat16):
                        kv = tr.inject(message, r)
                finally:
                    hook.remove()
                if i < 3 and mode == 'matched':
                    tr.train()
                    with torch.enable_grad(), torch.autocast('cuda', torch.bfloat16):
                        direct = unpack(tr.cache_project(source, target))
                    tr.eval()
                    torch.testing.assert_close(kv, direct, rtol=0, atol=0)
                    del direct
                logits = net(input_ids=x, past_key_values=pack(kv), use_cache=True).logits[0].float()
                stats[mode+'_loss'] = torch.nn.functional.cross_entropy(logits, y[0]).item()
                prob = logits[0].softmax(-1)
                if mode == 'matched':
                    base_mem, base_prob, base_kv = memory[0], prob, kv
                    continue
                stats[mode+'_memory_change'] = relative(base_mem,memory[0])
                for name, base, orig, changed in zip(('key','value'), base_kv, r, kv):
                    stats[mode+'_'+name+'_change'] = relative(base.float()-orig.float(), changed.float()-orig.float())
                stats[mode+'_first_tv'] = .5*(base_prob-prob).abs().sum().item()
                stats[mode+'_first_flip'] = (base_prob.argmax()!=prob.argmax()).item()
            # Remove only Eq. (10)'s cross-attention term, keeping the receiver path.
            # Zeroing the sender alone still leaves receiver summaries in memory.
            matched, capped = net.answer(row, msg, cfg['max_tokens'])
            hook = tr.cross.register_forward_hook(lambda m, a, out: (torch.zeros_like(out[0]), None))
            try:
                local, local_capped = net.answer(row, msg, cfg['max_tokens'])
            finally:
                hook.remove()
            stats['matched_em'], stats['matched_f1'] = score(matched, gold)
            stats['local_em'], stats['local_f1'] = score(local, gold)
            stats.update(local_same=matched == local, matched_capped=capped, local_capped=local_capped)
            records.append(stats)
            print(json.dumps(stats, allow_nan=False),file=f,flush=True)
            previous = msg
            del base_kv, s, r, source, target, kv
    print('step',state['step'],'examples',len(records))
    for key in records[0]:
        if key not in ('id','source'):
            print(key,statistics.mean(a[key] for a in records))


if __name__ == '__main__':
    main()
