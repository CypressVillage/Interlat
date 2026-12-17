"""CPU-only postflight. Compare actual predictions with selected official functions."""
import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import string
from tempfile import TemporaryDirectory
from unittest.mock import patch

from transformers import AutoTokenizer

from longbench import run
from longbench.audit import score, verify_existing


def official(path, names):
    # Avoid importing optional Chinese, ROUGE and other task dependencies.
    tree = ast.parse(path.read_text())
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    scope = dict(Counter=Counter, re=re, string=string)
    exec(compile(tree, str(path), 'exec'), scope)
    return scope


def check_predictions(lb, hp, mode='smoke'):
    qa = official(lb / 'LongBench/metrics.py', ['normalize_answer', 'f1_score', 'qa_f1_score'])
    em = official(hp / 'hotpot_evaluate_v1.py', ['normalize_answer', 'exact_match_score'])
    rows = run.read(run.ROOT / mode / 'scores.json')
    count = 50 if mode == 'smoke' else 500
    run.check(len(rows) == count, 'Coverage')
    totals = {g: [] for g in run.GROUPS}
    for row in rows:
        answer, refs = row['answer'], row['refs']
        f = max(qa['qa_f1_score'](answer, ref) for ref in refs)
        e = any(em['exact_match_score'](answer, ref) for ref in refs)
        run.check(abs(row['metrics']['f1']-f) < 1e-12 and row['metrics']['em'] == e, row['position'])
        totals[row['role']].append(f)
    run.check(score('Yes, indeed', ['yes']) == (2/3, 0), 'Special-answer rule')
    run.check(score('The CAT!', ['no', 'cat']) == (1, 1), 'Multiple references')
    run.check(score('  ', ['unknown']) == (0, 0), 'Empty output')
    print(f'Official F1 and EM: {count}/{count}; edge cases passed')
    # Match the order of floating point operations in LongBench/eval.py.
    reporting = {}
    for g, values in totals.items():
        total = 0.
        for value in values:
            total += value
        reporting[g] = round(100 * total / len(values), 2)
    print('Official F1 (%)', reporting)
    return reporting


def check_resume():
    tok = AutoTokenizer.from_pretrained(run.SNAPSHOT, local_files_only=True)
    rows = run.dataset()
    sample = run.read(run.ROOT / 'smoke.json')
    job = next(run.jobs(sample))
    rec = run.read(job[-1])
    for key, bad in [('position', 1), ('role', 'S128'), ('id', 'other'), ('attempt', 'invalid'),
                     ('limit', 128), ('input_ids', rec['input_ids'][:-1]), ('pure_first', False),
                     ('cache_length', 1), ('ttft_ms', 0)]:
        try:
            verify_existing(tok, rows, job, {**rec, key: bad}, {})
        except ValueError:
            continue
        raise AssertionError(key)
    # Simulate interruption just before the last atomic rename, outside the run.
    with TemporaryDirectory(dir='/tmp/opencode') as tmp:
        copy = Path(tmp)
        (copy / 'records').mkdir()
        for name in ('manifest.json', 'identity.json', 'attempts', 'mapping.json', 'sample.json',
                     'lengths.json', 'smoke.json'):
            (copy / name).symlink_to((run.ROOT / name).resolve())
        for _, _, _, path in run.jobs(sample):
            dst = copy / 'records' / path.name
            dst.write_bytes(path.read_bytes())
            dst.with_suffix('.sha256').write_bytes(path.with_suffix('.sha256').read_bytes())
        dst.rename(dst.with_suffix('.pending'))
        dst.with_suffix('.sha256').unlink()
        with patch.object(run, 'ROOT', copy), patch.object(run, 'monitor', side_effect=AssertionError('GPU launch')):
            run.run(tok, rows, sample)
        run.check(run.sha(dst) == run.sha(path), 'Pending recovery')
    print('Corrupt checkpoints rejected; pending recovery without GPU passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('longbench', type=Path)
    parser.add_argument('hotpot', type=Path)
    args = parser.parse_args()
    check_predictions(args.longbench, args.hotpot)
    check_resume()
