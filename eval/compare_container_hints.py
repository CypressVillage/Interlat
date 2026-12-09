"""Verify and compare completed pure-container runs against the archived Experiment A."""

import argparse
import json
from pathlib import Path

from eval.eval_text_communication import summarize, task_type
from eval.no_comm import CONTAINER_HINT, container_controls, mapping_sha256
from eval.run_information_asymmetry_local import ARCHIVE, CONFIG, load_config, validate_step0_rows, verify_container_inputs
from utils.hashing import sha256_file, write_json


def read_json(path):
    return json.loads(path.read_text())


def load_arm(path, rows):
    ids = [row['id'] for row in rows]
    done = read_json(path / 'complete.json')
    if (done['episodes'] != len(ids) or sha256_file(path / 'summary.json') != done['summary_sha256']
            or {p.parent.name for p in path.glob('seen_*/episode.json')} != set(ids)):
        raise ValueError(f'Incomplete or inconsistent run: {path}')
    records = {key: read_json(path / key / 'episode.json') for key in ids}
    if any(record['id'] != key or record['success'] != (record['reason'] == 'won')
           or record['reason'] == 'execution_error' for key, record in records.items()):
        raise ValueError(f'Invalid episode: {path}')
    summary = summarize(list(records.values()), rows)
    summary['scope'] = 'full valid_seen'
    saved = read_json(path / 'summary.json')
    if any(saved[key] != value for key, value in summary.items()):
        raise ValueError(f'Cannot reproduce summary from episode files: {path}')
    return records, summary, read_json(path / 'config.json')


def compare(root, rows, inputs, receivers=('base', 'finetuned')):
    result = {'template': CONTAINER_HINT, 'input_sha256': sha256_file(inputs), 'receivers': {}}
    for name in receivers:
        previous = ARCHIVE / 'receiver_full' / name
        no_comm, no_summary, no_config = load_arm(previous / 'no_comm', rows)
        full, full_summary, full_config = load_arm(previous / 'matched', rows)
        arms = {'no_comm': no_summary, 'plan_matched': full_summary}
        pure = {}
        for condition in ('matched', 'mismatched'):
            records, summary, config = load_arm(root / name / condition, rows)
            hints, mapping = container_controls(inputs, rows, condition, 42)
            new_inference = {k: v for k, v in config['inference'].items() if k != 'url'}
            provenance = config['container_hints']
            if (any(config[k] != full_config[k] or config[k] != no_config[k] for k in (
                    'checkpoint_metadata', 'config_sha256', 'data_sha256', 'ids', 'protocol',
                    'settings', 'validation_sha256', 'versions'))
                    or new_inference != {k: v for k, v in full_config['inference'].items() if k != 'url'}
                    or any(config['code'][key] != digest for key, digest in full_config['code'].items()
                           if key not in ('eval/no_comm.py', 'data_collection/prepare_information_asymmetry.py'))
                    or config['communication'] != 'container_' + condition
                    or provenance != {'sha256': result['input_sha256'], 'template': CONTAINER_HINT,
                        'mapping': mapping, 'mapping_sha256': mapping_sha256(mapping),
                        'mismatch_seed': 42 if condition == 'mismatched' else None}):
                raise ValueError(f'Unexpected config or input difference: {name}/{condition}')
            for key, record in records.items():
                baseline = no_comm[key]['initial_messages']
                source = mapping[key]
                expected = [*baseline[:-1], {**baseline[-1],
                    'content': baseline[-1]['content'] + '\n\n' + hints[source]}]
                if record['hint_source_id'] != source or record['initial_messages'] != expected:
                    raise ValueError(f'Unexpected initial prompt: {name}/{condition}/{key}')
            arms['container_' + condition] = summary
            pure[condition] = records
        contrasts = {}
        for label, old, new in (
                ('no_comm_to_container_matched', no_comm, pure['matched']),
                ('container_mismatched_to_matched', pure['mismatched'], pure['matched']),
                ('plan_matched_to_container_matched', full, pure['matched'])):
            by_family = {}
            for row in rows:
                key = row['id']
                family = by_family.setdefault(task_type(row), {'fail_to_success': [], 'success_to_fail': []})
                if not old[key]['success'] and new[key]['success']:
                    family['fail_to_success'].append(key)
                elif old[key]['success'] and not new[key]['success']:
                    family['success_to_fail'].append(key)
            totals = {direction: sum(len(f[direction]) for f in by_family.values())
                      for direction in ('fail_to_success', 'success_to_fail')}
            contrasts[label] = {**totals, 'delta_pp':
                100 * (totals['fail_to_success'] - totals['success_to_fail']) / len(rows), 'by_family': by_family}
        result['receivers'][name] = {'arms': arms, 'paired_contrasts': contrasts}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    config = load_config(CONFIG)
    rows = validate_step0_rows(config)
    inputs = ARCHIVE / 'sender_inputs.jsonl'
    verify_container_inputs(inputs, config, rows)
    output = args.run_dir / 'verified_comparison.json'
    write_json(output, compare(args.run_dir, rows, inputs))
    print(output)


if __name__ == '__main__':
    main()
