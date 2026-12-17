"""User-requested diagnostic; never write to the 32-token pilot directory."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess as sp
import time
import traceback
import uuid

from transformers import AutoTokenizer

from longbench import run as base
from longbench.audit import source_hash, validate_sample, verify
from longbench.run import check, encode, read, save, sha

OLD = base.ROOT
ROOT = Path('data/runs/longbench_receiver1024')
ROLES = {'five': base.GROUPS, 'extra': ('S256', 'G5')}
ANSWER = 1024
PILOT = '43fc3603cc645ee918551fb3e1cd8c549f9f80b9b6feef54c9f17e874bcf6903'
SOURCE = '468199eb33a9fc084f6c141f5c483a655842f895'


def record_path(root, pos, role):
    return root / 'records' / f'{pos:03d}-{role}.json'


def prepare(tok):
    rows = base.dataset()
    sample, _ = validate_sample(rows)
    pilot = OLD / 'full/audit.json'
    check(sha(pilot) == PILOT, 'Original audit changed')
    audit = read(pilot)
    for name in ('scores', 'tables'):
        check(sha(OLD / f'full/{name}.json') == audit[name], name)
    bound = 0
    for name, digest in audit['records'].items():
        path = OLD / 'records' / name
        check(sha(path) == digest, path)
        if '-G' in name:
            bound = max(bound, read(path)['input_tokens'] + ANSWER)
    check(len(audit['records']) == 700 and bound <= 32768, 'Receiver context')
    sender_bound = max(len(base.chat(tok, base.sender(rows[e['index']]['context'], 256))) + 256 for e in sample)
    check(sender_bound <= 32768, 'Sender context')
    sources = ['longbench/run.py', 'longbench/worker.py', 'longbench/audit.py',
               'longbench/protocol.json', 'uv.lock', 'data_collection/inspection_sender.py',
               'data_collection/inspection_sender_worker.py']
    for name in sources:
        check(sha(Path(name)) == source_hash(SOURCE, name), name)
    manifest = dict(original_audit=PILOT, original_manifest=sha(OLD / 'manifest.json'),
                    original=read(OLD / 'manifest.json'), receiver_max_new_tokens=ANSWER,
                    extra_sender_max_new_tokens=256, source_commit=SOURCE,
                    runner=sha(Path(__file__)), receiver_bound=bound, sender_bound=sender_bound,
                    roles=ROLES, cohorts=[10, 100], purpose='user-requested budget diagnostic',
                    reused='only S32/S128 text and historical sender costs from original audit')
    save(ROOT / 'manifest.json', manifest)
    print('Five receiver / extra sender bounds', bound, sender_bound, flush=True)
    return rows, sample


def inputs(rows, entry, pos, role):
    row = rows[entry['index']]
    if role == 'S256':
        return base.sender(row['context'], 256), None, 256, pos % 2 == 0
    if role == 'G0':
        message = None
    elif role in ('G1', 'G2'):
        message = rows[entry['index' if role == 'G1' else 'mismatch']]['context']
    else:
        src = {'G3': 'S32', 'G4': 'S128', 'G5': 'S256'}[role]
        message = read(record_path(ROOT if role == 'G5' else OLD, pos, src))['text']
    return base.receiver(row['input'], message), message, ANSWER, None


def resources():
    mem = {k: int(v.split()[0]) for k, v in (s.split(':') for s in Path('/proc/meminfo').read_text().splitlines())
           if k in ('MemAvailable', 'SwapFree')}
    gpu = sp.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,power.draw',
                           '--format=csv,noheader'], text=True).strip()
    free = shutil.disk_usage(ROOT).free
    with (ROOT / 'resources.jsonl').open('ab') as out:
        out.write(encode(dict(time=time.time(), memory_kib=mem, disk_bytes=free, gpu=gpu)) + b'\n')
    check(mem['MemAvailable'] > 10*1024**2 and free > 1024**3, 'Resource pressure')
    return mem['MemAvailable']


def validate(tok, rows, job, rec, identity):
    pos, entry, role, path = job
    check(rec['role'] == role and rec['position'] == pos and all(rec[k] == v for k, v in entry.items()), path)
    folder = ROOT / 'attempts' / rec['attempt']
    meta = read(folder / 'run.json')
    check(meta['manifest'] == identity and role in ROLES[meta['stage']] and meta['start'] < rec['finished']
          and meta['command'] == base.command() and meta['runner'] == source_hash(meta['commit'], 'longbench/diagnostic.py')
          and meta['runner'] == sha(Path(__file__)), 'Run identity')
    loaded = read(folder / 'loaded.json')
    check(loaded['gpu'] == 'NVIDIA GB10' and loaded['torch'] == '2.13.0+cu130'
          and loaded['transformers'] == '5.12.1', 'Environment')
    user, msg, budget, order = inputs(rows, entry, pos, role)
    verify(tok, rec, user, budget, order)
    if role in base.GROUPS:
        prior = read(record_path(OLD, pos, role))
        check(rec['input_ids'] == prior['input_ids'], 'Receiver input changed')
        if pos < 10:
            check(rec['output_ids'][:32] == prior['output_ids'], 'Investigate smoke prefix divergence')
    if role == 'S256':
        check(rec['text'].strip(), 'Empty summary')
    else:
        costs = base.payload(tok, msg)
        check(all(costs[k] == rec[k] for k in ('body_tokens', 'utf8', 'gzip9')), 'Body mismatch')
        n = len(base.chat(tok, base.receiver(rows[entry['index']]['input'], None)))
        check(rec['prefix_tokens'] == rec['input_tokens']-n, 'Prefix mismatch')


def jobs(stage, sample):
    for pos, entry in enumerate(sample):
        for role in ROLES[stage]:
            yield pos, entry, role, record_path(ROOT, pos, role)


def seal(stage, n, hashes, identity):
    check(len(hashes) == n*len(ROLES[stage]), 'Missing requests')
    save(ROOT / f'{stage}-{n}.json', dict(manifest=identity, stage=stage, count=n, records=hashes))


def inspect(tok, rows, sample, stage, identity):
    hashes, todo = {}, []
    for job in jobs(stage, sample):
        pos, entry, role, path = job
        pending = path.with_suffix('.pending')
        marker = path.with_suffix('.sha256')
        check(not (pending.exists() and path.exists()), 'Conflicting checkpoint')
        if not pending.exists() and not path.exists():
            check(not marker.exists(), 'Missing record')
            todo.append(job)
            continue
        check(not todo, 'Non-contiguous records')
        src = pending if pending.exists() else path
        validate(tok, rows, job, read(src), identity)
        if src == pending:
            save(marker, sha(src))
            src.replace(path)
        check(sha(path) == read(marker), path)
        hashes[path.name] = sha(path)
        if len(hashes) == len(ROLES[stage])*10:
            seal(stage, 10, hashes, identity)
    return hashes, todo


def execute(stage, tok, rows, sample, identity):
    if stage == 'extra':
        check((ROOT / 'five-100.json').exists(), 'Complete five groups first')
        previous = read(ROOT / 'five-100.json')
        expected = {job[-1].name: sha(job[-1]) for job in jobs('five', sample)}
        check(previous['manifest'] == identity and previous['records'] == expected, 'Five groups changed')
    hashes, todo = inspect(tok, rows, sample, stage, identity)
    print(stage, 'new requests', len(todo), flush=True)
    if not todo:
        seal(stage, 100, hashes, identity)
        return
    check(resources() > 32*1024**2, 'Insufficient free memory')
    for name, digest in (base.WEIGHTS | base.METADATA).items():
        check(sha(base.SNAPSHOT / name) == digest, name)
    attempt = uuid.uuid4().hex
    folder = ROOT / 'attempts' / attempt
    folder.mkdir(parents=True)
    cmd = base.command()
    commit = sp.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    check(source_hash(commit, 'longbench/diagnostic.py') == sha(Path(__file__)), 'Commit diagnostic runner first')
    save(folder / 'run.json', dict(commit=commit, runner=sha(Path(__file__)), command=cmd,
                                   start=time.time(), stage=stage, manifest=identity, requests=len(todo)))
    print('Starting', attempt, commit, flush=True)
    with (folder / 'worker.log').open('wb') as log, sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log) as proc:
        try:
            save(folder / 'loaded.json', base.receive(proc, log))
            for job in todo:
                pos, entry, role, path = job
                resources()
                user, msg, budget, order = inputs(rows, entry, pos, role)
                rec = base.request(proc, log, tok, user, budget, order)
                rec.update(position=pos, role=role, attempt=attempt, finished=time.time(), **entry)
                if role != 'S256':
                    rec.update(base.payload(tok, msg))
                    n = len(base.chat(tok, base.receiver(rows[entry['index']]['input'], None)))
                    rec['prefix_tokens'] = rec['input_tokens']-n
                staged = path.with_suffix('.pending')
                save(staged, rec)
                validate(tok, rows, job, rec, identity)
                hashes[path.name] = sha(staged)
                save(path.with_suffix('.sha256'), hashes[path.name])
                staged.replace(path)
                if len(hashes) == 10*len(ROLES[stage]):
                    seal(stage, 10, hashes, identity)
                    print('Smoke passed', stage, len(hashes), flush=True)
                if role == ROLES[stage][-1] and (pos+1) % 10 == 0:
                    print('Completed', pos+1, flush=True)
        finally:
            proc.stdin.close()
        check(proc.wait() == 0, 'Worker exit')
    resources()
    save(folder / 'done.json', dict(end=time.time(), new_records=len(todo)))
    seal(stage, 100, hashes, identity)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=ROLES)
    args = parser.parse_args()
    for name in ('GH_TOKEN', 'GITHUB_TOKEN'):
        os.environ.pop(name, None)
    (ROOT / 'records').mkdir(parents=True, exist_ok=True)
    with (ROOT / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tok = AutoTokenizer.from_pretrained(base.SNAPSHOT, local_files_only=True)
        rows, sample = prepare(tok)
        execute(args.stage, tok, rows, sample, sha(ROOT / 'manifest.json'))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if ROOT.is_dir():
            with (ROOT / 'errors.jsonl').open('ab') as out:
                out.write(encode(dict(time=time.time(), error=traceback.format_exc())) + b'\n')
        raise
