"""Reconstruct exact ChatML independently from the source archive and score after inference."""
import argparse
from collections import Counter
import gzip
import hashlib
import math
from functools import lru_cache
from pathlib import Path
import random
import re
import statistics
import string
import subprocess

import numpy as np
from transformers import AutoTokenizer

from longbench.run import (CFG, CODE, GROUPS, ROOT, SNAPSHOT, check, command, dataset, jobs, read,
                           save, sha)

ORIGINAL = '46fedec09941b64d9fdce78c8eef99658dd0eb2d'


@lru_cache(None)
def source_hash(commit, name):
    check(re.fullmatch('[0-9a-f]{40}', commit), 'Commit')
    return hashlib.sha256(subprocess.check_output(['git', 'show', f'{commit}:{name}'])).hexdigest()


def compatible(identity):
    check(identity['manifest'] == sha(ROOT / 'manifest.json') ==
          '9865eb8ee206e9522885bc21f809675db2dad41132f8a0f57ca0e6c21d787196', 'Manifest')
    expected = {'longbench/run.py', 'longbench/worker.py', 'longbench/protocol.json', 'uv.lock',
                'data_collection/inspection_sender.py', 'data_collection/inspection_sender_worker.py'}
    check(identity['sources'].keys() == expected, 'Incomplete sources')
    for name, digest in identity['sources'].items():
        if name == 'longbench/run.py' and digest == source_hash(ORIGINAL, name):
            continue  # Historical pilot host before stricter resume gates; GPU worker unchanged.
        check(sha(Path(name)) == digest, name)


def attempt_info(rec):
    attempt = rec['attempt']
    check(re.fullmatch('[a-f0-9]{32}', attempt), 'Attempt ID')
    folder = ROOT / 'attempts' / attempt
    run = read(folder / 'run.json')
    compatible(run['identity'])
    check(run['command'] == command() and run['count'] in (10, 100) and rec['position'] < run['count']
          and run['start'] < rec['finished'], 'Attempt metadata')
    check(run['identity']['sources']['longbench/run.py'] == source_hash(run['commit'], 'longbench/run.py'),
          'Uncommitted host source')
    env = read(folder / 'loaded.json')
    check(env['gpu'] == 'NVIDIA GB10' and env['torch'] == '2.13.0+cu130' and env['transformers'] == '5.12.1'
          and env['load_s'] > 0 and env['warmup_s'] > 0, 'Attempt environment')
    return dict(commit=run['commit'], env=env)


def normalize(text):
    lower = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', lower).split())


def score(answer, refs):
    pred = normalize(answer)
    if not pred:
        return 0., 0
    words = Counter(pred.split())
    f1 = em = 0
    for ref in refs:
        gold = normalize(ref)
        target = Counter(gold.split())
        overlap = sum((words & target).values())
        f1 = max(f1, 2 * overlap / (words.total() + target.total()))
        em = max(em, int(gold == pred))
    return f1, em


def chatml(user):
    return ('<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
            '<|im_end|>\n<|im_start|>user\n' + user + '<|im_end|>\n<|im_start|>assistant\n')


def verify(tok, rec, user, limit, pure_first=None):
    ids = rec['input_ids']
    out = rec['output_ids']
    decode = lambda seq: tok.decode(seq, clean_up_tokenization_spaces=False)
    check(decode(ids) == chatml(user) and tok.encode(chatml(user), add_special_tokens=False) == ids,
          'Noncanonical GPU input')
    check(rec['input_tokens'] == len(ids) <= 32768-limit and rec['limit'] == limit, 'Input length')
    check(rec['cache_length'] == len(ids)+len(out)-1, 'KV length')
    check(out and all(type(i) is int and 0 <= i < len(tok) for i in out), 'Non-token output')
    eos = out[-1] in CFG['eos']
    check(rec['generated_tokens'] == len(out) <= limit and (eos or len(out) == limit)
          and not set(out[:-1]).intersection(CFG['eos']) and rec['stop'] == ('eos' if eos else 'length'), 'EOS')
    check(rec['raw'] == decode(out) and rec['text'] == decode(out[:-1] if eos else out), 'Decode')
    check(0 < rec['prefill_ms'] <= rec['ttft_ms'] <= rec['total_ms'] < math.inf
          and math.isclose(rec['prefill_ms'] + rec['decode_ms'], rec['total_ms']), 'Timing')
    if pure_first is not None:
        check(rec['pure_first'] is pure_first and 0 < rec['pure_ms'] < math.inf, 'Standalone forward')
    else:
        check('pure_ms' not in rec, 'Unexpected timing')


def validate_sample(rows):
    manifest = read(ROOT / 'manifest.json')
    check(manifest['protocol'] == CFG, 'Protocol')
    for name, expected in manifest['hashes'].items():
        check(sha(ROOT / f'{name}.json') == expected, name)
    identity = read(ROOT / 'identity.json')
    compatible(identity)
    sample = read(ROOT / 'sample.json')
    idx = random.Random(42).sample(range(200), 100)
    perm = idx.copy()
    rng = random.Random(42)
    while True:
        rng.shuffle(perm)
        if all(a != b for a, b in zip(idx, perm)):
            break
    check(read(ROOT / 'mapping.json') == [list(p) for p in zip(idx, perm)], 'Mapping')
    check(read(ROOT / 'smoke.json') == sample[:10] and len(sample) == 100, 'Cohort')
    for i, j, entry in zip(idx, perm, sample):
        check(entry == dict(index=i, mismatch=j, id=rows[i]['_id'], mismatch_id=rows[j]['_id'])
              and rows[i]['context'].encode() != rows[j]['context'].encode(), 'Mismatched pair')
    return sample, identity


def verify_existing(tok, rows, job, rec, summaries):
    pos, entry, role, path = job
    check(rec['position'] == pos and rec['role'] == role and all(rec[k] == v for k, v in entry.items()), path)
    attempt_info(rec)
    row = rows[entry['index']]
    if role in ('S32', 'S128'):
        budget = int(role[1:])
        user = CFG['sender'].format(context=row['context'], limit=budget)
        verify(tok, rec, user, budget, (pos % 2 == 0) == (budget == 32))
        check(rec['text'].strip(), 'Empty summary')
        summaries[pos, budget] = rec['text']
    else:
        msg = {'G0': None, 'G1': row['context'], 'G2': rows[entry['mismatch']]['context'],
               'G3': summaries[pos, 32], 'G4': summaries[pos, 128]}[role]
        user = CFG['receiver'].format(question=row['input'])
        if msg is not None:
            user = CFG['prefix'].format(message=msg) + user
        verify(tok, rec, user, 32)


def audit(mode, require_pass=False):
    tok = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    rows = dataset()
    sample, _ = validate_sample(rows)
    lengths = read(ROOT / 'lengths.json')
    n = 10 if mode == 'smoke' else 100
    sample = sample[:n]
    expected = {job[-1] for job in jobs(sample)}
    found = set((ROOT / 'records').glob('*.json'))
    check(found == expected or (mode == 'smoke' and expected <= found and all(
        int(p.name[:3]) >= 10 for p in found-expected)), 'Missing/extra records')
    hashes, senders, inputs, results, attempts = {}, {}, {}, [], {}
    for pos, entry, role, path in jobs(sample):
        hashes[path.name] = sha(path)
        check(hashes[path.name] == read(path.with_suffix('.sha256')), path)
        rec = read(path)
        check(rec['position'] == pos and rec['role'] == role and all(rec[k] == v for k, v in entry.items()), path)
        attempt = rec['attempt']
        attempts[attempt] = attempt_info(rec)
        row = rows[entry['index']]
        if role in ('S32', 'S128'):
            budget = int(role[1:])
            user = CFG['sender'].format(context=row['context'], limit=budget)
            verify(tok, rec, user, budget, (pos % 2 == 0) == (budget == 32))
            check(rec['text'].strip(), 'Empty summary')
            senders[pos, budget] = rec
            continue
        s = {'G3': senders[pos, 32], 'G4': senders[pos, 128]}.get(role)
        msg = {'G0': None, 'G1': row['context'], 'G2': rows[entry['mismatch']]['context'],
               'G3': senders[pos, 32]['text'], 'G4': senders[pos, 128]['text']}[role]
        user = CFG['receiver'].format(question=row['input'])
        if msg is not None:
            user = CFG['prefix'].format(message=msg) + user
        verify(tok, rec, user, 32)
        if role == 'G0':
            inputs[pos] = len(rec['input_ids'])
        raw = (msg or '').encode()
        check(rec['utf8'] == len(raw) and rec['gzip9'] == (len(gzip.compress(raw, 9, mtime=0)) if raw else 0)
              and rec['body_tokens'] == len(tok.encode(msg or '', add_special_tokens=False))
              and rec['prefix_tokens'] == len(rec['input_ids']) - inputs[pos], 'Payload')
        answer = rec['text'].strip()
        f1, em = score(answer, row['answers'])
        sender_ms = s['total_ms'] if s else 0
        metrics = {k: rec[k] for k in ('body_tokens', 'prefix_tokens', 'utf8', 'gzip9', 'input_tokens',
                                       'generated_tokens', 'prefill_ms', 'ttft_ms', 'decode_ms', 'total_ms',
                                       'encode_ms', 'gzip_ms')}
        metrics.update(f1=f1, em=em, wrapper_delta=rec['prefix_tokens']-rec['body_tokens'],
                       sender_ms=sender_ms, chain_ms=sender_ms+rec['total_ms'],
                       document_tokens=lengths[entry['index']]['tokens'])
        if s:
            metrics.update({'sender_'+k: s[k] for k in ('input_tokens', 'generated_tokens', 'pure_ms',
                                                        'prefill_ms', 'ttft_ms', 'decode_ms')})
            metrics.update(ratio=sender_ms/s['pure_ms'], extra_ms=sender_ms-s['pure_ms'])
        results.append(dict(position=pos, role=role, question=row['input'], raw=rec['raw'], answer=answer,
                            refs=row['answers'], stop=rec['stop'], invalid=not normalize(answer),
                            summary=s['text'] if s else None, metrics=metrics, **entry))
    folder = ROOT / mode
    folder.mkdir(exist_ok=True)
    if require_pass:
        check(all(not r['invalid'] for r in results), 'Inspect invalid answers')
        check(all((folder / name).is_file() for name in ('scores.json', 'tables.json', 'audit.json')), 'Incomplete audit')
    save(folder / 'scores.json', results)
    save(folder / 'tables.json', aggregate(results))
    save(folder / 'audit.json', dict(records=hashes, attempts=attempts, questions=n, passed=not any(r['invalid'] for r in results),
                                    invalid=sum(r['invalid'] for r in results),
                                    answer_caps=sum(r['stop'] == 'length' for r in results),
                                    script=sha(CODE / 'audit.py'), scores=sha(folder / 'scores.json'),
                                    tables=sha(folder / 'tables.json')))
    print(folder, 'records:', len(hashes), 'audit SHA256:', sha(folder / 'audit.json'))


def aggregate(results):
    by_group = {g: [r['metrics'] for r in results if r['role'] == g] for g in GROUPS}
    tables = {}
    for g, metrics in by_group.items():
        stats = {}
        for key in metrics[0]:
            x = [m[key] for m in metrics]
            stats[key] = dict(mean=statistics.mean(x), median=statistics.median(x), p90=float(np.percentile(x, 90)))
        if g in ('G3', 'G4'):
            stats['ratio_of_means'] = stats['sender_ms']['mean']/stats['sender_pure_ms']['mean']
        tables[g] = stats
    n = len(by_group['G0'])
    bootstrap = np.random.default_rng(42).integers(n, size=(10000, n))
    paired = {}
    for a, b in [(1, 0), (1, 2), (1, 3), (1, 4), (4, 3), (3, 0), (4, 0)]:
        pairs = list(zip(by_group[f'G{a}'], by_group[f'G{b}']))
        delta = np.array([x['f1']-y['f1'] for x, y in pairs])
        paired[f'G{a}-G{b}'] = dict(f1=float(delta.mean()),
                                    ci95=np.percentile(delta[bootstrap].mean(axis=1), [2.5, 97.5]).tolist(),
                                    gains=[i for i, (x, y) in enumerate(pairs) if x['em'] > y['em']],
                                    losses=[i for i, (x, y) in enumerate(pairs) if x['em'] < y['em']])
    # Equal-size halves on the same original-document ranking for every condition.
    order = sorted(range(n), key=lambda i: by_group['G0'][i]['document_tokens'])
    halves = {}
    for label, positions in [('short', order[:n//2]), ('long', order[n//2:])]:
        halves[label] = dict(positions=positions,
                             f1={g: statistics.mean(ms[i]['f1'] for i in positions)
                                 for g, ms in by_group.items()})
    endings = {}
    for g in GROUPS:
        subset = [r for r in results if r['role'] == g]
        endings[g] = dict(capped=[r['position'] for r in subset if r['stop'] == 'length'],
                          eos_at_limit=[r['position'] for r in subset if r['stop'] == 'eos'
                                        and r['metrics']['generated_tokens'] == 32],
                          eos_before_limit=[r['position'] for r in subset if r['stop'] == 'eos'
                                            and r['metrics']['generated_tokens'] < 32],
                          empty=[r['position'] for r in subset if not r['answer']],
                          invalid=[r['position'] for r in subset if r['invalid']])
    return dict(groups=tables, paired=paired, length_halves=halves, endings=endings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'full'])
    audit(parser.parse_args().mode)
