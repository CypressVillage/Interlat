"""Export compact review evidence; raw trajectories and model weights stay local."""
import argparse
import csv
import io
import json
from pathlib import Path

from utils.hashing import sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=Path('data/runs/step0_a100_20261203'))
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'artifacts')
    args = parser.parse_args()
    train = args.run_root / 'receiver_train/full_seed0'
    paired = args.run_root / 'eval/paired_no_comm_20261205_a02'
    rows = json.loads((paired / 'paired_results.json').read_text())
    inputs = {r['id']: r for r in map(json.loads, (args.run_root / 'valid_seen.jsonl').read_text().splitlines())}
    assert len(rows) == len(inputs) == 140
    output = io.StringIO(newline='')
    fields = ['id', 'task_type', 'game_sha256', 'base_success', 'finetuned_success',
              'base_steps', 'finetuned_steps', 'base_reason', 'finetuned_reason',
              'base_episode_sha256', 'finetuned_episode_sha256']
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        paths = [paired / label / row['id'] / 'episode.json' for label in ('base', 'finetuned')]
        before, after = [json.loads(path.read_text()) for path in paths]
        assert before['initial_messages'] == after['initial_messages'] == inputs[row['id']]['messages']
        assert before['turns'][0]['input_ids'] == after['turns'][0]['input_ids']
        assert before['success'] == row['base_success'] and after['success'] == row['finetuned_success']
        writer.writerow({**row, 'game_sha256': inputs[row['id']]['game_sha256'],
            'base_steps': before['n_steps'], 'finetuned_steps': after['n_steps'],
            'base_reason': before['reason'], 'finetuned_reason': after['reason'],
            'base_episode_sha256': sha256_file(paths[0]), 'finetuned_episode_sha256': sha256_file(paths[1])})
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / 'per-question.csv').write_text(output.getvalue())
    sources = {
        'training-run-manifest.json': train / 'run_manifest.json',
        'training-complete.json': train / 'complete.json',
        'export-diagnostics.json': train / 'export_diagnostics.json',
        'paired-summary.json': paired / 'paired_summary.json',
        'evaluation-protocol.json': paired / 'protocol.json',
        'evaluation-base-config.json': paired / 'base/config.json',
        'evaluation-finetuned-config.json': paired / 'finetuned/config.json',
    }
    for name, source in sources.items():
        write_json(args.out_dir / name, json.loads(source.read_text()))
    selection = [r for r in map(json.loads, (train / 'metrics.jsonl').read_text().splitlines())
                 if r['phase'] == 'selection']
    assert len(selection) == 6
    write_json(args.out_dir / 'selection-nll.json', selection)
    write_json(args.out_dir / 'source-artifact-hashes.json',
               {str(path): sha256_file(path) for path in sources.values()})
    snapshot = args.out_dir / 'execution_snapshot'
    snapshot.mkdir(exist_ok=False)
    controller = paired / 'run_paired_eval.py'
    protocol = json.loads((paired / 'protocol.json').read_text())
    assert sha256_file(controller) == protocol['script_sha256']
    (snapshot / 'run_paired_eval.py').write_bytes(controller.read_bytes())
    (snapshot / 'verify_export.py').write_bytes((args.run_root / 'verify_export.py').read_bytes())
    print('Exported 140 paired rows and compact provenance:', args.out_dir)


if __name__ == '__main__':
    main()
