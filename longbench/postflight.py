"""Offline audit of a completed run, including official scores and smoke reuse."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess

import numpy as np

from longbench.audit import audit, source_hash
from longbench.check_smoke import check_predictions
from longbench.run import CODE, GROUPS, ROOT, check, read, save, sha


def describe(values):
    return dict(mean=mean(values), median=median(values), p90=float(np.percentile(values, 90)))


def official_checkout(path, commit):
    def git(*args):
        return subprocess.check_output(['git', '-C', path, *args], text=True).strip()
    check(git('rev-parse', 'HEAD') == commit and not git('status', '--porcelain'), path)


def attempts(records):
    groups = defaultdict(list)
    for name in records:
        record = read(ROOT / 'records' / name)
        groups[record['attempt']].append(record)
    result = {}
    for key, rows in groups.items():
        folder = ROOT / 'attempts' / key
        meta = read(folder / 'run.json')
        env = read(folder / 'loaded.json')
        for name, digest in meta['identity']['sources'].items():
            check(digest == source_hash(meta['commit'], name), name)
        if meta['count'] == 100:
            proof = meta['confirmation']
            check(proof['audit'] == sha(ROOT / 'smoke/audit.json')
                  and proof['manifest'] == sha(ROOT / 'manifest.json'), 'Handoff fingerprint')
            if proof.get('source') == 'user_confirmation':
                check(proof['api_verified'] is False and proof['comment_url'] is None
                      and proof['published_by_user'] is True
                      and proof['record_sha256'] == read(ROOT / 'user-confirmation.sha256'), 'User confirmation')
            else:
                check(proof['verified'] is True, 'API verification')
        done = read(folder / 'done.json') if (folder / 'done.json').exists() else None
        if done:
            check(done['new_records'] == len(rows) and done['end'] >= max(r['finished'] for r in rows), key)
        result[key] = dict(commit=meta['commit'], records=len(rows), start=meta['start'],
                           elapsed_s=done['end']-meta['start'] if done else None,
                           load_s=env['load_s'], warmup_s=env['warmup_s'],
                           peak_allocated_gib=max(r['peak_allocated'] for r in rows)/2**30,
                           peak_reserved_gib=max(r['peak_reserved'] for r in rows)/2**30,
                           timed_s=sum(r['total_ms']+r.get('pure_ms', 0) for r in rows)/1000)
    return result


def report(lb, hp):
    official_checkout(lb, '2e00731f8d0bff23dc4325161044d0ed8af94c1e')
    official_checkout(hp, '3635853403a8735609ee997664e1528f4480762a')
    audit('smoke', require_pass=True)
    audit('full')
    folder = ROOT / 'full'
    full = read(folder / 'audit.json')
    smoke = read(ROOT / 'smoke/audit.json')
    check(len(full['records']) == 700 and len(smoke['records']) == 70
          and smoke['records'].items() <= full['records'].items(), 'Smoke reuse')
    check(not list((ROOT / 'records').glob('*.pending')), 'Pending records')
    scores = read(folder / 'scores.json')
    check(scores[:50] == read(ROOT / 'smoke/scores.json'), 'Smoke scores changed')
    tables = read(folder / 'tables.json')
    official = check_predictions(lb, hp, 'full')
    costs = {}
    for g in GROUPS:
        rows = [r for r in scores if r['role'] == g]
        check([r['position'] for r in rows] == list(range(100)), g)
        ms = [r['metrics'] for r in rows]
        for m in ms:
            check(math.isclose(m['chain_ms'], m['sender_ms']+m['prefill_ms']+m['decode_ms'])
                  and m['encode_ms'] >= 0 and m['gzip_ms'] >= 0, 'Chain timing')
        for name in ms[0]:
            check(describe([m[name] for m in ms]) == tables['groups'][g][name], name)
        costs[g] = dict(em_pct=sum(m['em'] for m in ms), f1_pct=official[g],
                        model_ms=describe([m['chain_ms'] for m in ms]),
                        model_plus_utf8_ms=describe([m['chain_ms']+m['encode_ms'] for m in ms]),
                        model_plus_utf8_gzip_ms=describe([m['chain_ms']+m['encode_ms']+m['gzip_ms'] for m in ms]),
                        answer_replacement=[r['position'] for r in rows if '\ufffd' in r['answer']])
        if g in ('G3', 'G4'):
            limit = 32 if g == 'G3' else 128
            summaries = [read(ROOT / f'records/{i:03d}-S{limit}.json') for i in range(100)]
            costs[g].update(sender_caps=sum(s['stop'] == 'length' for s in summaries),
                            sender_eos_at_limit=sum(s['stop'] == 'eos' and s['generated_tokens'] == limit
                                                    for s in summaries),
                            sender_replacement=[s['position'] for s in summaries if '\ufffd' in s['text']],
                            pure_first=sum(s['pure_first'] for s in summaries))
    resources = [json.loads(line) for line in (ROOT / 'resources.jsonl').read_bytes().splitlines()]
    result = dict(official_and_costs=costs, attempts=attempts(full['records']),
                  monitor_samples=len(resources), min_available_gib=min(x['memory_kib']['MemAvailable'] for x in resources)/2**20,
                  min_disk_tib=min(x['disk_bytes'] for x in resources)/2**40,
                  max_temp_c=max(int(x['utilization_temp_power'].split(',')[1]) for x in resources),
                  hashes={str(p): sha(p) for p in [folder / 'audit.json', ROOT / 'resources.jsonl',
                          CODE / 'postflight.py', CODE / 'check_smoke.py', lb / 'LongBench/metrics.py',
                          hp / 'hotpot_evaluate_v1.py']})
    save(folder / 'postflight.json', result)
    print('Postflight SHA256:', sha(folder / 'postflight.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('longbench', type=Path)
    parser.add_argument('hotpot', type=Path)
    args = parser.parse_args()
    report(args.longbench, args.hotpot)
