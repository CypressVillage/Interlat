"""Offline comparisons of newly measured 1024-token answers and the archived pilot."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from transformers import AutoTokenizer

from longbench import diagnostic as diag
from longbench import run as base
from longbench.audit import normalize, score
from longbench.check_smoke import official
from longbench.postflight import describe, official_checkout
from longbench.run import check, read, save, sha

ROOT, OLD = diag.ROOT, diag.OLD
GROUPS = (*base.GROUPS, 'G5')


def paired(pairs):
    """A minus B. Bootstrap entire sampled questions, even for the pooled capped subset."""
    if not pairs:
        return None
    gains, losses = [], []
    by_question = defaultdict(list)
    for a, b in pairs:
        check(a['position'] == b['position'] and a['id'] == b['id'], 'Unpaired answers')
        key = f"{a['position']:03d}-{a['role']}"
        if a['em'] > b['em']:
            gains.append(key)
        if a['em'] < b['em']:
            losses.append(key)
        by_question[a['position']].append(a['f1'] - b['f1'])
    groups = list(by_question.values())
    draws = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    estimates = np.array(list(map(sum, groups)))[draws].sum(axis=1) / np.array(list(map(len, groups)))[draws].sum(axis=1)
    return dict(n=len(pairs), questions=len(groups), gains=gains, losses=losses,
                f1_change=mean(a['f1']-b['f1'] for a, b in pairs),
                ci95=np.percentile(estimates, [2.5, 97.5]).tolist(),
                em_change=mean(a['em']-b['em'] for a, b in pairs),
                f1_up=sum(a['f1'] > b['f1'] for a, b in pairs),
                f1_down=sum(a['f1'] < b['f1'] for a, b in pairs),
                left_f1=mean(a['f1'] for a, _ in pairs), right_f1=mean(b['f1'] for _, b in pairs))


def summarize(rows):
    total = 0.
    for row in rows:
        total += row['f1']
    return dict(f1_pct=round(100 * total / len(rows), 2), em_pct=sum(r['em'] for r in rows),
                costs={k: describe([r['costs'][k] for r in rows]) for k in rows[0]['costs']},
                capped=[r['position'] for r in rows if r['stop'] == 'length'],
                eos_at_limit=[r['position'] for r in rows if r['stop'] == 'eos'
                              and r['costs']['generated_tokens'] == diag.ANSWER],
                invalid=[r['position'] for r in rows if not normalize(r['answer'])],
                replacement=[r['position'] for r in rows if '\ufffd' in r['answer']])


def get_costs(rec, sender):
    costs = {k: rec[k] for k in ('input_tokens', 'generated_tokens', 'prefix_tokens', 'utf8', 'gzip9',
                                  'body_tokens', 'encode_ms', 'gzip_ms', 'prefill_ms', 'ttft_ms', 'decode_ms', 'total_ms')}
    costs['wrapper_delta'] = rec['prefix_tokens']-rec['body_tokens']
    costs['sender_ms'] = sender['total_ms'] if sender else 0
    costs['chain_ms'] = costs['sender_ms']+rec['total_ms']
    costs['chain_plus_utf8_ms'] = costs['chain_ms'] + rec['encode_ms']
    costs['chain_plus_gzip_ms'] = costs['chain_plus_utf8_ms'] + rec['gzip_ms']
    if sender:
        costs.update({'sender_'+k: sender[k] for k in ('input_tokens', 'generated_tokens', 'pure_ms',
                                                       'prefill_ms', 'ttft_ms', 'decode_ms')})
        costs.update(ratio=sender['total_ms']/sender['pure_ms'], extra_ms=sender['total_ms']-sender['pure_ms'])
    return costs


def analyze(stage, lb, hp):
    official_checkout(lb, '2e00731f8d0bff23dc4325161044d0ed8af94c1e')
    official_checkout(hp, '3635853403a8735609ee997664e1528f4480762a')
    f1_fn = official(lb / 'LongBench/metrics.py', ['normalize_answer', 'f1_score', 'qa_f1_score'])['qa_f1_score']
    em_fn = official(hp / 'hotpot_evaluate_v1.py', ['normalize_answer', 'exact_match_score'])['exact_match_score']
    tok = AutoTokenizer.from_pretrained(base.SNAPSHOT, local_files_only=True)
    rows, sample = diag.prepare(tok)
    identity = sha(ROOT / 'manifest.json')
    old_scores = {(r['position'], r['role']): r for r in read(OLD / 'full/scores.json')}
    groups = GROUPS if stage == 'all' else base.GROUPS
    new = {g: [] for g in groups}
    changed = defaultdict(list)
    attempts = defaultdict(list)
    records = {}
    for batch in (('five', 'extra') if stage == 'all' else ('five',)):
        seals = {n: read(ROOT / f'{batch}-{n}.json') for n in (10, 100)}
        for n, seal in seals.items():
            check(seal['stage'] == batch and seal['count'] == n and seal['manifest'] == identity
                  and len(seal['records']) == n * len(diag.ROLES[batch]), 'Stage seal')
        for job in diag.jobs(batch, sample):
            pos, entry, role, path = job
            digest = sha(path)
            check(digest == read(path.with_suffix('.sha256')) == seals[100]['records'][path.name], path)
            if pos < 10:
                check(digest == seals[10]['records'][path.name], 'Smoke record changed')
            records[path.name] = digest
            rec = read(path)
            diag.validate(tok, rows, job, rec, identity)
            attempts[rec['attempt']].append(rec)
            if role == 'S256':
                continue
            row = rows[entry['index']]
            answer = rec['text'].strip()
            f1 = max(f1_fn(answer, ref) for ref in row['answers'])
            em = int(any(em_fn(answer, ref) for ref in row['answers']))
            f, e = score(answer, row['answers'])
            check(math.isclose(f, f1, abs_tol=1e-12) and e == em, 'Official score mismatch')
            sender, src = None, None
            if role in ('G3', 'G4', 'G5'):
                src = diag.record_path(ROOT if role == 'G5' else OLD, pos,
                                       {'G3': 'S32', 'G4': 'S128', 'G5': 'S256'}[role])
                sender = read(src)
            result = dict(**entry, position=pos, role=role, question=row['input'], refs=row['answers'],
                          raw=rec['raw'], answer=answer, f1=f1, em=em, stop=rec['stop'],
                          sender_source=str(src) if src else None, historical_sender=role in ('G3', 'G4'),
                          sender_text=sender['text'] if sender else None, costs=get_costs(rec, sender))
            new[role].append(result)
            if role == 'G5':
                continue
            old = read(diag.record_path(OLD, pos, role))
            previous = old_scores[pos, role]
            prior_f1 = max(f1_fn(previous['answer'], ref) for ref in row['answers'])
            check(math.isclose(previous['metrics']['f1'], prior_f1, abs_tol=1e-12), 'Prior F1')
            prior = dict(position=pos, id=entry['id'], role=role, f1=prior_f1, em=previous['metrics']['em'])
            result.update(old_answer=previous['answer'], old_f1=prior_f1, old_em=prior['em'], old_stop=old['stop'],
                          prefix_equal=old['output_ids'] == rec['output_ids'][:32],
                          identical_ids=old['output_ids'] == rec['output_ids'],
                          old_generated_tokens=old['generated_tokens'], delta_f1=f1-prior_f1, delta_em=em-prior['em'])
            changed[role].append((result, prior))
    if stage == 'all':
        check({p.name for p in (ROOT/'records').glob('*.json')} == set(records)
              and not list((ROOT/'records').glob('*.pending')), 'Unexpected records')
    pooled = [pair for g in base.GROUPS for pair in changed[g]]
    check(len(pooled) == 500 and sum(a['old_stop'] == 'length' for a, _ in pooled) == 45, 'Pilot size')
    changes = {}
    for g, pairs in [*changed.items(), ('pooled', pooled)]:
        capped = [(a, b) for a, b in pairs if a['old_stop'] == 'length']
        changes[g] = dict(all=paired(pairs), old_capped=paired(capped),
                          prefix_equal=sum(a['prefix_equal'] for a, _ in pairs),
                          identical_ids=sum(a['identical_ids'] for a, _ in pairs),
                          natural_end_changed=sum(a['old_stop'] == 'eos' and not a['identical_ids'] for a, _ in pairs))
    summary = {g: summarize(new[g]) for g in groups}
    for g in groups[3:]:
        costs = summary[g]['costs']
        summary[g]['ratio_of_means'] = costs['sender_ms']['mean']/costs['sender_pure_ms']['mean']
        summaries = [read(Path(r['sender_source'])) for r in new[g]]
        summary[g]['sender_capped'] = sum(x['stop'] == 'length' for x in summaries)
        summary[g]['sender_pure_first'] = sum(x['pure_first'] for x in summaries)
        summary[g]['sender_replacement'] = [x['position'] for x in summaries if '\ufffd' in x['text']]
    comparisons = {a+'-'+b: paired(list(zip(new[a], new[b]))) for a in groups for b in groups if a != b}
    provenance = {}
    samples = [json.loads(line) for line in (ROOT / 'resources.jsonl').read_bytes().splitlines()]
    for key, items in attempts.items():
        folder = ROOT / 'attempts' / key
        meta = read(folder / 'run.json')
        done = read(folder / 'done.json') if (folder / 'done.json').is_file() else None
        if done:
            check(done['new_records'] == len(items), 'Attempt coverage')
        end = done['end'] if done else max(i['finished'] for i in items)
        points = [p for p in samples if meta['start'] <= p['time'] <= end]
        provenance[key] = dict(stage=meta['stage'], commit=meta['commit'], n=len(items),
                               elapsed_s=done['end']-meta['start'] if done else None,
                               resources=len(points), min_available_gib=min(p['memory_kib']['MemAvailable'] for p in points)/2**20,
                               min_disk_tib=min(p['disk_bytes'] for p in points)/2**40,
                               max_temp_c=max(int(p['gpu'].split(',')[1]) for p in points),
                               peak_gib=max(i['peak_allocated'] for i in items)/2**30,
                               reserved_gib=max(i['peak_reserved'] for i in items)/2**30)
    folder = ROOT / stage
    folder.mkdir(exist_ok=True)
    save(folder / 'scores.json', [r for g in groups for r in new[g]])
    save(folder / 'tables.json', dict(groups=summary, changes=changes, paired=comparisons))
    save(folder / 'audit.json', dict(manifest=identity, original=diag.PILOT, records=records,
                                     attempts=provenance, official_answers=sum(map(len, new.values())),
                                     script=sha(Path(__file__)), scores=sha(folder/'scores.json'),
                                     tables=sha(folder/'tables.json')))
    print('Audit', sha(folder/'audit.json'), 'F1/EM', {g: (v['f1_pct'], v['em_pct']) for g, v in summary.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['five', 'all'])
    parser.add_argument('lb', type=Path)
    parser.add_argument('hp', type=Path)
    args = parser.parse_args()
    analyze(args.stage, args.lb, args.hp)
