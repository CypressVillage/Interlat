"""Evaluate the public translator on the filtered dev probe or full validation split."""
import argparse
import json
from pathlib import Path

import torch
from kvloom.eval.datasets.hotpotqa import HotpotQaBridgeDataset
from kvloom.eval.datasets.protocol import SplitEvidenceExample
from kvloom.session.channel import LatentChannel
from kvloom.training.data import encode_example

from .cache import Bridge
from .data import digest, load
from .evaluate import evaluate_pairs


def examples(cfg, folder, native, validation=False):
    split = 'validation' if validation else 'dev'
    data = json.loads((folder/f'{split}-input.json').read_text())
    seen = set(data['seen'])
    result = []
    for row, gold in load(cfg['data'], split, 5899 if validation else 100, cfg['reference']):
        rid = row['id']
        if not validation and rid in seen:
            continue
        if native:
            ex = HotpotQaBridgeDataset().to_example(data['raw'][rid])
        else:
            contexts = ['\n\n'.join(t+'\n'+b for t,b in row[k]) for k in ('sender','receiver')]
            ex = SplitEvidenceExample(rid, row['question'], *contexts, (gold,))
        assert ex.example_id == rid and ex.answers == (gold,) and ex.question == row['question']
        result.append((dict(id=rid,example=ex),gold))
    assert len(result) == (5899 if validation else 97)
    return result


@torch.no_grad()
def check_native(net, rows):
    # Compare the split transport path with upstream's unsplit generation.
    ref = LatentChannel(sharer=net.model_list[1], receiver=net.model_list[0],
                        translator=net.translator.core)
    tok = net.tokens[0]
    for row, _ in rows[:3]:
        batch = encode_example(row['example'], sharer_tokenizer=net.tokens[1],
                               receiver_tokenizer=tok, device=net.device)
        output = ref.generate(sharer_ids=batch['sharer_ids'], receiver_ids=batch['receiver_ids'],
                              max_new_tokens=64, eos_token_id=tok.eos_token_id)
        pred, _ = net.answer(row,net.encode(row),64)
        if tok.decode(output[0],skip_special_tokens=True) != pred:
            raise RuntimeError('Prediction disagrees with upstream generate()')
    print('Upstream generation matched on 3 examples',flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--validation', action='store_true')
    args = cli.parse_args()
    folder = Path.home()/'xkv-runs/kvloom-public'
    weights = folder/'llama-3.2-3b-instruct__qwen3-0.6b__hotpotqa-bridge.pt'
    assert digest(weights)=='607ef3270657294e33b83947bdda282a006802f9834a984eb849e866f4938035'
    cfg = dict(sender='~/llama32-3b-it-kvloom', receiver='~/qwen3-06b-pilot',
               data='~/hotpot-bridge-devonly',reference='../repro/hotpot-bridge/fingerprints.json',
               width=128,slots=3,max_tokens=64,translator='kvloom',public_weights=str(weights))
    net = Bridge(cfg)
    args.out.mkdir(parents=True)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    for protocol in ('native','project'):
        rows = examples(cfg,folder,protocol=='native',args.validation)
        check_native(net, rows)
        evaluate_pairs(net,rows,cfg,args.out/f'{protocol}.jsonl','public-'+protocol)


if __name__ == '__main__':
    main()
