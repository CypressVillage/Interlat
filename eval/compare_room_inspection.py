"""Rebuild the five inspection tables from a complete pilot or full valid_seen run."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median
import tempfile
import zlib

import numpy as np

from eval.eval_text_communication import summarize, task_type
from eval.no_comm import mapping_sha256
from eval.room_inspection import BASELINES, PILOT, ROOMS, ROOMS_SHA, TEMPLATE, TEMPLATE_SHA, WRAPPER
from eval.run_information_asymmetry_local import ARCHIVE, CODE_ROOT, DATA_SHA, MAPPING_SHA
from utils.hashing import sha256_file, write_json


TASKS = CODE_ROOT / 'data/runs/step0_a100_20261203/valid_seen.jsonl'
LENGTHS = CODE_ROOT / 'docs/runs/2026-12-15-inspection/lengths.csv'
LENGTH_SHA = 'd4f1470b5974f02ad6c0d9d1eb414ed2231e6ba8a28881d2c317aaeaafcbce2a'
RECEIVERS = ('base', 'finetuned')
ARMS = ('no_comm', 'log', 'inventory_mismatched', 'inventory', 'summary32', 'summary128')
SENDER_TIMES = ('pure_prefill_ms', 'prefill_ms', 'decode_ms', 'total_ms')
TURN_TIMES = ('model_ms', 'forward_ms', 'overlap_ms', 'server_ms', 'http_ms')
TIMES = ('first_prefill_ms', 'first_ttft_ms', *TURN_TIMES, 'env_ms', 'episode_ms')
COUNTS = ('first_input_tokens', 'input_tokens', 'generated_tokens')


def check(ok, context):
    if not ok:
        raise ValueError(f'Invalid or incomplete inspection data: {context}')


def read(path):
    return json.loads(path.read_bytes())


def index(rows, ids, context):
    rows = list(rows)
    check([r['id'] for r in rows] == ids, context)
    return {r['id']: r for r in rows}


def lines(path, ids):
    return index(map(json.loads, path.read_bytes().splitlines()), ids, path)


def fixed_inputs():
    ids = [f'seen_{i:03d}' for i in range(140)]
    for path, digest in ((TASKS, DATA_SHA), (ROOMS, ROOMS_SHA), (LENGTHS, LENGTH_SHA), (TEMPLATE, TEMPLATE_SHA)):
        check(sha256_file(path) == digest, path)
    tasks, rooms = lines(TASKS, ids), lines(ROOMS, ids)
    with LENGTHS.open() as f:
        lengths = index(csv.DictReader(f), ids, LENGTHS)
    mapping = read(ARCHIVE / 'receiver_full/base/mismatched/config.json')['sender_plans']['mapping']
    check(mapping_sha256(mapping) == MAPPING_SHA, 'archived permutation')
    return tasks, rooms, lengths, mapping


def cost(text, tokens):
    raw = text.encode('utf-8')
    return dict(message_tokens=tokens, utf8_bytes=len(raw), gzip_bytes=len(gzip.compress(raw, 9, mtime=0)),
                message_sha256=hashlib.sha256(raw).hexdigest())


def durations(row, keys, context):
    for key in keys:
        value = row[key]
        check(type(value) in (int, float) and math.isfinite(value) and value >= 0, (context, key))


def sender(root, ids, lengths):
    results, digests, flat = {}, {}, []
    for limit in (32, 128):
        folder = root / 'sender' / str(limit)
        path = folder / 'summaries.jsonl'
        name = f'summary{limit}'
        digests[name] = sha256_file(path)
        marker = read(folder / 'complete.json')
        check(marker['summaries_sha256'] == digests[name] and marker['count'] == len(ids)
              and marker['config_sha256'] == sha256_file(folder / 'config.json'), path)
        results[name] = lines(path, ids)
        for key, row in results[name].items():
            n = row['generated_tokens']
            check(row['limit'] == limit and row['log_sha256'] == lengths[key]['log_sha256']
                  and 0 < n == len(row['token_ids']) <= limit and row['input_tokens'] > 0
                  and (row['stop_reason'] == 'eos' or (row['stop_reason'] == 'length' and n == limit)), (name, key))
            durations(row['timing'], SENDER_TIMES, (name, key))
            times = {k: row['timing'][k] for k in SENDER_TIMES}
            check(min(times[k] for k in ('pure_prefill_ms', 'prefill_ms', 'total_ms')) > 0 and
                  math.isclose(times['prefill_ms'] + times['decode_ms'], times['total_ms']), (name, key))
            flat.append(dict(id=key, limit=limit, input_tokens=row['input_tokens'], generated_tokens=n,
                             stop_reason=row['stop_reason'], **times,
                             extra_ms=times['total_ms'] - times['pure_prefill_ms']))
    return results, digests, flat


def payloads(ids, rooms, lengths, mapping, summaries):
    messages, costs = {}, {}
    for name in ARMS:
        for key in ids:
            source = mapping[key] if name == 'inventory_mismatched' else key
            if name == 'no_comm':
                text, source = None, None
                stats = dict(message_tokens=0, utf8_bytes=0, gzip_bytes=0, message_sha256=None)
            elif name in summaries:
                item = summaries[name][key]
                text = item['text']
                stats = cost(text, item['message_tokens'])
                check(stats['message_sha256'] == item['text_sha256'] and
                      all(stats[k] == item[k] for k in ('utf8_bytes', 'gzip_bytes')), (name, key))
            else:
                field = 'log' if name == 'log' else 'inventory'
                text = rooms[source][field]
                entry = lengths[source]
                stats = cost(text, int(entry[field + '_tokens']))
                check(stats['message_sha256'] == entry[field + '_sha256'] and
                      stats['gzip_bytes'] == int(entry[field + '_gzip']) and
                      stats['utf8_bytes'] == int(entry[field + '_bytes']), (name, key))
            messages[name, key] = text
            costs[name, key] = dict(source_id=source, **stats)
    return messages, costs


def episode_metrics(rec, historical):
    key, turns, n, reason = rec['id'], rec['turns'], rec['n_steps'], rec['reason']
    failed_turn = reason in ('parse_error', 'max_tokens')
    check((failed_turn or reason in ('won', 'done_not_won', 'max_steps')) and 'error' not in rec
          and rec['success'] is (reason == 'won') and 0 < len(turns) == n + int(failed_turn) <= 20
          and (reason != 'max_steps' or n == 20)
          and all(len(rec[k]) == n for k in ('actions', 'observations', 'admissible', 'outputs')), (key, reason))
    check(all(0 < len(t['token_ids']) == t['generated_tokens'] <= 512 and t['input_ids'] for t in turns), key)
    stats = dict(success=int(rec['success']), reason=reason, actions=n, turns=len(turns),
                 not_admissible=rec['admissible'].count(False),
                 nothing_happens=sum(o.strip() == 'Nothing happens.' for o in rec['observations']),
                 consecutive_repeats=sum(a == b for a, b in itertools.pairwise(rec['actions'])),
                 first_input_tokens=len(turns[0]['input_ids']), input_tokens=sum(len(t['input_ids']) for t in turns),
                 generated_tokens=sum(t['generated_tokens'] for t in turns))
    timing = dict.fromkeys(TIMES)
    timing['episode_ms'] = 1000 * rec['seconds']
    if not historical:
        episode = rec['timing']
        measurements = [turn['timing'] for turn in turns]
        for turn, t in zip(turns, measurements):
            durations(t, TURN_TIMES, key)
            check(t['generated_tokens'] == turn['generated_tokens'] and t['input_tokens'] == len(turn['input_ids']), key)
        check(measurements[0]['cached_tokens'] == 0 and all(stats[k] == episode[k] for k in COUNTS), key)
        for field in TIMES:
            if field in TURN_TIMES:
                timing[field] = sum(t[field] for t in measurements)
                if field in episode:
                    check(math.isclose(timing[field], episode[field], abs_tol=0.01, rel_tol=1e-5), (key, field))
            else:
                timing[field] = episode[field]
        durations(timing, [k for k in TIMES if k != 'first_ttft_ms' or timing[k] is not None], key)
        check(all(timing[k] > 0 for k in ('model_ms', 'first_prefill_ms', 'episode_ms')), key)
    return {**stats, **timing}


def load_group(folder, receiver, name, tasks, ids, mapping, digests, messages, costs, stage):
    historical = name == 'no_comm'
    config, marker = read(folder / 'config.json'), read(folder / 'complete.json')
    all_ids = list(tasks) if historical else ids
    scope = 'full valid_seen' if historical else stage + ' valid_seen'
    check(config['ids'] == all_ids and config['data_sha256'] == DATA_SHA and config['communication'] == name
          and config['scope'] == scope and marker['episodes'] == len(all_ids)
          and marker['summary_sha256'] == sha256_file(folder / 'summary.json')
          and sorted(p.parent.name for p in folder.glob('seen_*/episode.json')) == all_ids, folder)
    if historical:
        check(sha256_file(folder / 'config.json') == BASELINES[receiver], folder)
    else:
        check(config['stage'] == stage and config['receiver'] == receiver and config['mapping'] == mapping
              and config['mapping_sha256'] == MAPPING_SHA and config['rooms_sha256'] == ROOMS_SHA
              and config['template_sha256'] == TEMPLATE_SHA and config['summaries_sha256'] == digests.get(name)
              and marker['config_sha256'] == sha256_file(folder / 'config.json')
              and sorted(marker['episode_sha256']) == ids, folder)
    metrics, records = {}, []
    for key in all_ids:
        path = folder / key / 'episode.json'
        rec = read(path)
        expected = tasks[key]['messages']
        if not historical:
            check(sha256_file(path) == marker['episode_sha256'][key] and rec['communication'] == name and
                  all(rec[k] == costs[name, key][k] for k in ('source_id', 'message_sha256')), path)
            suffix = '\n\n' + WRAPPER.format(message=messages[name, key])
            expected = [*expected[:-1], {**expected[-1], 'content': expected[-1]['content'] + suffix}]
        check(rec['id'] == key and rec['initial_messages'] == expected, path)
        metrics[key] = episode_metrics(rec, historical)
        records.append(rec)
    recomputed = summarize(records, [tasks[k] for k in all_ids])
    recomputed.update(scope=scope, communication=name)
    summary = read(folder / 'summary.json')
    check(all(summary[k] == v for k, v in recomputed.items()), folder / 'summary.json')
    if historical:
        check(summary['successes'] == {'base': 53, 'finetuned': 107}[receiver], folder)
    return metrics


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return dict(n=0, mean=None, median=None, p90=None)
    return dict(n=len(values), mean=mean(values), median=median(values), p90=values[math.ceil(.9 * len(values)) - 1])


def metrics_table(rows, fields):
    return {k: distribution(r[k] for r in rows) for k in fields}


def paired(before, after, ids, bootstrap=None):
    outcomes = {'00': [], '01': [], '10': [], '11': []}
    delta = []
    for key in ids:
        a, b = before[key]['success'], after[key]['success']
        outcomes[f'{a}{b}'].append(key)
        delta.append(b - a)
    gains, losses = len(outcomes['01']), len(outcomes['10'])
    result = dict(n=len(ids), fail_to_success=gains, success_to_fail=losses,
                  both_won=len(outcomes['11']), both_failed=len(outcomes['00']), delta_pp=100 * mean(delta),
                  gained_ids=outcomes['01'], lost_ids=outcomes['10'])
    if bootstrap is not None:
        n = gains + losses
        result['mcnemar_exact_two_sided'] = min(1., 2 * sum(math.comb(n, j) for j in range(min(gains, losses) + 1)) / 2**n)
        result['paired_bootstrap_95_pp'] = np.percentile(100 * np.asarray(delta)[bootstrap].mean(axis=1), [2.5, 97.5]).tolist()
    return result


def tables(rows, sender_rows, stage):
    ids = [r['id'] for r in rows if r['receiver'] == 'base' and r['condition'] == 'no_comm']
    groups = {(receiver, name): index((r for r in rows if r['receiver'] == receiver and r['condition'] == name), ids, name)
              for receiver in RECEIVERS for name in ARMS}
    families = sorted({r['family'] for r in rows})
    strata = {'all': ids, **{f: [key for key, r in groups['base', 'no_comm'].items() if r['family'] == f] for f in families}}
    bootstrap = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids))) if stage == 'full' else None
    report = dict(success=[], communication=[], sender=[], receiver=[], by_family=[], paired=[], failures=[], gain_difference=[])
    for name in ARMS:
        data = list(groups['base', name].values())
        report['communication'].append(dict(condition=name, **metrics_table(data, ('message_tokens', 'utf8_bytes', 'gzip_bytes'))))
    for limit in (32, 128):
        data = [r for r in sender_rows if r['limit'] == limit]
        report['sender'].append(dict(limit=limit, eos=sum(r['stop_reason'] == 'eos' for r in data),
            length=sum(r['stop_reason'] == 'length' for r in data),
            ratio_of_means=mean(r['total_ms'] for r in data) / mean(r['pure_prefill_ms'] for r in data),
            **metrics_table(data, ('input_tokens', 'generated_tokens', *SENDER_TIMES, 'extra_ms'))))
    for (receiver, name), by_id in groups.items():
        label = dict(receiver=receiver, condition=name)
        data = list(by_id.values())
        for family, keys in strata.items():
            wins = sum(by_id[k]['success'] for k in keys)
            report['success' if family == 'all' else 'by_family'].append(dict(**label, family=family,
                n=len(keys), wins=wins, rate=wins / len(keys)))
        failed = [r for r in data if not r['success']]
        report['failures'].append(dict(**label, failures=len(failed), execution_errors=0,
            **{why: sum(r['reason'] == why for r in failed) for why in ('max_steps', 'parse_error', 'max_tokens', 'done_not_won')},
            **{k: sum(r[k] for r in data) for k in ('not_admissible', 'nothing_happens', 'consecutive_repeats')}))
        for subset, items in [('all', data), ('won', [r for r in data if r['success']]), ('failed', failed)]:
            per_turn = (sum(r['model_ms'] for r in items) / sum(r['turns'] for r in items)
                        if items and name != 'no_comm' else None)
            report['receiver'].append(dict(**label, subset=subset, n=len(items), model_ms_per_turn=per_turn,
                **metrics_table(items, (*COUNTS, *TIMES, 'actions', 'turns', 'first_extra_tokens'))))
    for receiver in RECEIVERS:
        for a, b in itertools.combinations(ARMS, 2):
            for family, keys in strata.items():
                diff = paired(groups[receiver, a], groups[receiver, b], keys, bootstrap if family == 'all' else None)
                report['paired'].append(dict(receiver=receiver, before=a, after=b, family=family, **diff))
    for name in ARMS[1:]:
        gains = {r: [groups[r, name][k]['success'] - groups[r, 'no_comm'][k]['success'] for k in ids] for r in RECEIVERS}
        diff = np.subtract(gains['finetuned'], gains['base'])
        report['gain_difference'].append(dict(condition=name, finetuned_minus_base_gain_pp=float(100 * diff.mean()),
            paired_bootstrap_95_pp=None if bootstrap is None else np.percentile(100 * diff[bootstrap].mean(axis=1), [2.5, 97.5]).tolist()))
    return report


def analyze(root):
    stage = root.name
    check(stage in ('pilot', 'full'), root)
    tasks, rooms, lengths, mapping = fixed_inputs()
    ids = list(tasks) if stage == 'full' else PILOT
    summaries, digests, sender_rows = sender(root, ids, lengths)
    messages, costs = payloads(ids, rooms, lengths, mapping, summaries)
    rows, provenance = [], {}
    for receiver in RECEIVERS:
        baseline = {}
        for name in ARMS:
            folder = (ARCHIVE / 'receiver_full' if name == 'no_comm' else root) / receiver / name
            metrics = load_group(folder, receiver, name, tasks, ids, mapping, digests, messages, costs, stage)
            provenance[f'{receiver}/{name}'] = {k: sha256_file(folder / k) for k in ('complete.json', 'config.json', 'summary.json')}
            if name == 'no_comm':
                baseline = metrics
            for key in ids:
                rows.append(dict(receiver=receiver, condition=name, id=key, game_sha256=tasks[key]['game_sha256'],
                    family=task_type(tasks[key]), **costs[name, key], **metrics[key],
                    first_extra_tokens=metrics[key]['first_input_tokens'] - baseline[key]['first_input_tokens']))
    report = tables(rows, sender_rows, stage)
    report['provenance'] = dict(stage=stage, ids=ids, tasks=DATA_SHA, rooms=ROOMS_SHA, template=TEMPLATE_SHA,
        mapping=MAPPING_SHA, summaries=digests, groups=provenance, zlib=zlib.ZLIB_RUNTIME_VERSION,
        numpy=np.__version__, script_sha256=sha256_file(__file__))
    report['notes'] = [
        'Pilot is for implementation checks only. Historical no_comm has only wall-clock episode_ms; null is unavailable.',
        'Message body only; independent gzip level 9, mtime 0. Nearest-rank p90. Token counts are not network bits.',
        'Sender pure prefill includes the matching limit-specific template, no decode. Extra = total minus pure.',
        'Receiver model_ms spans first forward start to final valid sample; forward_ms sums useful forwards. Extra forwards are overlap_ms.',
        'Action diagnostics count all turns with executed actions, not causal explanations. No list match need not mean rejection.',
        'Full overall contrasts only: exploratory, unadjusted exact McNemar and paired percentile bootstrap, 10000 resamples of tasks, seed 42.'
    ]
    return rows, sender_rows, report


def save(root, rows, sender_rows, report):
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        target = Path(tmp)
        for name, data in [('per_question', rows), ('per_sender', sender_rows),
                           *((k, report[k]) for k in ('success', 'by_family', 'paired', 'failures'))]:
            with (target / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
                writer.writeheader()
                for row in data:
                    writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
        write_json(target / 'tables.json', report)
        hashes = {p.name: sha256_file(p) for p in sorted(target.iterdir())}
        write_json(target / 'complete.json', hashes)
        for name in [*hashes, 'complete.json']:
            (target / name).replace(out / name)
    print(out / 'tables.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='stage directory ending in pilot or full')
    run = parser.parse_args().run.resolve()
    save(run, *analyze(run))
