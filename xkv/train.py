"""Run with uv from the Interlat root. Checkpoints contain only the translator and optimizer."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
import transformers

from .cache import Bridge
from .data import load, digest
from .evaluate import evaluate_pairs
from .separation import backward_batch


@torch.no_grad()
def evaluate(net, rows, identity=False):
    net.translator.eval()
    values = [net.loss(row, identity and i < 3).item() for i, row in enumerate(rows)]
    if not all(map(math.isfinite, values)):
        raise FloatingPointError('Non-finite probe loss')
    return statistics.mean(values)


def save(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('config', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--stop-at', type=int)
    args = cli.parse_args()
    cfg = json.loads(args.config.read_text())
    out = args.out
    out.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(cfg['seed'])
    train, dev = [load(cfg['data'], s, cfg[s+'_count'], cfg['reference']) for s in ('train', 'dev')]
    if {x['id'] for x, _ in train} & {x['id'] for x, _ in dev}:
        raise ValueError('Train/dev overlap')
    probe = train[:cfg['probe_count']]
    net = Bridge(cfg)
    tr = net.translator
    opt = torch.optim.AdamW(tr.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    batch = cfg['batch']
    per_epoch = math.ceil(len(train)/batch)
    steps = cfg['epochs'] * per_epoch
    warmup = max(1, math.ceil(steps * cfg['warmup']))
    meta = dict(config=cfg, reference_sha256=digest(Path(cfg['reference'])),
                torch=str(torch.__version__), transformers=transformers.__version__,
                trainable=sum(p.numel() for p in tr.parameters()), steps=steps, warmup=warmup)
    print(meta, flush=True)

    def log(**record):
        print(record, flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(record, allow_nan=False), file=f)

    start, best = 0, math.inf
    if args.resume:
        state = torch.load(out/'last.pt', map_location='cpu', weights_only=True)
        if state['meta'] != meta:
            raise ValueError('Incompatible run configuration')
        tr.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start, best = state['step'], state['best']
        replay = evaluate(net, probe)
        if not math.isclose(replay, state['probe'], abs_tol=1e-5):
            raise RuntimeError('Probe loss changed after reload')
        log(resumed=start, replay=replay)
    else:
        (out/'run.json').write_text(json.dumps(meta, indent=2))
        initial = evaluate(net, probe, True)
        print('Zero-initialization identity passed on 3 examples; initial probe:', initial, flush=True)
        log(step=0, probe=initial, dev=evaluate(net, dev), identity=3)

    for epoch in range(start//per_epoch, cfg['epochs']):
        order = list(range(len(train)))
        random.Random(cfg['seed']+epoch).shuffle(order)
        for offset in range(0, len(train), batch):
            step = epoch*per_epoch + offset//batch + 1
            if step <= start:
                continue
            indices = order[offset:offset+batch]
            begin = time.perf_counter()
            tr.train()
            opt.zero_grad(set_to_none=True)
            lr = cfg['lr'] * min(1., step/warmup)
            opt.param_groups[0]['lr'] = lr
            extra = {}
            if 'separation' in cfg:
                total, extra = backward_batch(net, train, indices, cfg['separation'])
            else:
                total = 0.
                for idx in indices:
                    loss = net.loss(train[idx]) / len(indices)
                    loss.backward()
                    total += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(tr.parameters(), cfg['clip'], error_if_nonfinite=True)
            send_grad = tr.sender_query.grad.norm().item()
            if step == 2 and send_grad == 0:
                raise RuntimeError('Sender pooling has no gradient after first update')
            if any(p.requires_grad or p.grad is not None for p in net.model_list.parameters()):
                raise RuntimeError('Unfrozen backbone')
            opt.step()
            torch.cuda.synchronize()
            log(step=step, batch_loss=total, lr=lr, grad_before_clip=norm.item(),
                sender_grad=send_grad, seconds=time.perf_counter()-begin, count=len(indices), **extra)
            if step % cfg['eval_every'] == 0 or step in (steps, args.stop_at):
                train_loss, dev_loss = evaluate(net, probe), evaluate(net, dev)
                log(step=step, probe=train_loss, dev=dev_loss, peak_bytes=torch.cuda.max_memory_allocated())
                state = dict(meta=meta, model=tr.state_dict(), step=step, probe=train_loss,
                             best=min(best, dev_loss), optimizer=opt.state_dict())
                if dev_loss < best:
                    best = dev_loss
                    save(out/'best.pt', state)
                save(out/'last.pt', state)
                if cfg.get('paired_dev_count'):
                    save(out/f'step-{step}.pt', state)
                    rows = dev[:cfg['paired_dev_count']]
                    scores = evaluate_pairs(net, rows, cfg, out/f'dev-{step}.jsonl', step)
                    log(step=step, paired=scores, dev_examples=len(rows))
                if step == args.stop_at:
                    return


if __name__ == '__main__':
    main()
