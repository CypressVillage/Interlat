"""Prepare an immutable sample, then stream anonymous requests to one offline worker."""
import argparse
from datetime import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess as sp
import time
import traceback
import uuid
import zipfile

from transformers import AutoTokenizer

from data_collection.inspection_sender import (IMAGE, METADATA, MODEL, REVISION, SNAPSHOT,
                                               WEIGHTS, encode, save, sha)

ROOT = Path('data/runs/longbench_v1')
CODE = Path('longbench')
CFG = json.loads((CODE / 'protocol.json').read_text())
GROUPS = ('G0', 'G1', 'G2', 'G3', 'G4')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def dataset():
    archive = ROOT / 'data.zip'
    check(sha(archive) == CFG['archive'], 'Archive SHA-256')
    with zipfile.ZipFile(archive) as z:
        with z.open(CFG['member']) as stream:
            rows = [json.loads(line) for line in stream]
    check(len(rows) == len({r['_id'] for r in rows}) == 200, 'HotpotQA IDs')
    check(all(r['dataset'] == 'hotpotqa' and r['context'] and r['input'] and r['answers'] for r in rows), 'Schema')
    return rows


def sender(context, limit):
    return CFG['sender'].format(context=context, limit=limit)


def receiver(question, message):
    prefix = '' if message is None else CFG['prefix'].format(message=message)
    return prefix + CFG['receiver'].format(question=question)


def chat(tok, user):
    return tok.apply_chat_template([dict(role='user', content=user)], add_generation_prompt=True, tokenize=True)


def body(tok, text):
    return tok.encode(text, add_special_tokens=False)


def prepare(tok):
    rows = dataset()
    indices = random.Random(CFG['seed']).sample(range(200), 100)
    rng = random.Random(CFG['seed'])
    other = indices.copy()
    while any(i == j for i, j in zip(indices, other)):
        rng.shuffle(other)
    check(all(rows[i]['context'] != rows[j]['context'] for i, j in zip(indices, other)), 'Identical distractor')
    sample = [dict(index=i, id=rows[i]['_id'], mismatch=j, mismatch_id=rows[j]['_id'])
              for i, j in zip(indices, other)]
    lengths = []
    for i, r in enumerate(rows):
        context = r['context']
        ids = body(tok, context)
        check(tok.decode(ids, clean_up_tokenization_spaces=False) == context, 'Context roundtrip')
        lengths.append(dict(index=i, id=r['_id'], metadata=r['length'], words=len(context.split()),
                            tokens=len(ids), sha256=hashlib.sha256(context.encode()).hexdigest()))
    bounds = []
    for i, j in zip(indices, other):
        r = rows[i]
        bounds.extend(len(chat(tok, sender(r['context'], n))) + n for n in CFG['summary_budgets'])
        bounds.extend(len(chat(tok, receiver(r['input'], msg))) + CFG['answer_budget']
                      for msg in (None, r['context'], rows[j]['context']))
    check(max(bounds) <= CFG['context_window'], f'Max prompt + budget: {max(bounds)}')
    artifacts = {'sample': sample, 'smoke': sample[:10], 'mapping': list(zip(indices, other)), 'lengths': lengths}
    for name, obj in artifacts.items():
        save(ROOT / f'{name}.json', obj)
    hashes = {key: sha(ROOT / f'{key}.json') for key in artifacts}
    save(ROOT / 'manifest.json', dict(protocol=CFG, model=MODEL, model_revision=REVISION,
                                      tokenizer_revision=REVISION, image=IMAGE, weights=WEIGHTS,
                                      metadata=METADATA, hashes=hashes, max_input_plus_budget=max(bounds)))
    print('max input + budget', max(bounds), 'fingerprints', hashes, flush=True)
    return rows, sample


def command():
    cmd = ['docker', 'run', '--rm', '--pull=never', '-i', '--network=none', '--gpus', 'all',
           '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=4']
    mounts = {'/worker.py': CODE / 'worker.py'}
    mounts.update({'/model/' + name: SNAPSHOT / name for name in WEIGHTS | METADATA})
    for target, source in mounts.items():
        cmd.extend(['--mount', f'type=bind,source={source.resolve(strict=True)},target={target},readonly'])
    return cmd + [IMAGE, 'uv', 'run', '--no-project', '--offline', '--python', '/usr/bin/python3.12',
                  'python', '-u', '/worker.py']


def monitor():
    mem = {k: int(v.split()[0]) for k, v in (line.split(':') for line in Path('/proc/meminfo').read_text().splitlines())
           if k in ('MemAvailable', 'SwapFree')}
    query = ['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,power.draw', '--format=csv,noheader']
    info = dict(time=time.time(), memory_kib=mem, disk_bytes=shutil.disk_usage(ROOT).free,
                utilization_temp_power=sp.check_output(query, text=True).strip())
    with (ROOT / 'resources.jsonl').open('ab') as out:
        out.write(encode(info) + b'\n')
    check(mem['MemAvailable'] > 10 * 1024**2 and info['disk_bytes'] > 1024**3, 'Resource pressure')
    return mem['MemAvailable']


def receive(proc, log):
    for line in proc.stdout:
        if line.startswith(b'QA:'):
            return json.loads(line[3:])
        log.write(line)
    raise RuntimeError(f'Worker stopped; inspect {log.name}')


def payload(tok, message):
    if message is None:
        return dict(body_tokens=0, utf8=0, gzip9=0, encode_ms=0, gzip_ms=0)
    t = time.perf_counter()
    raw = message.encode()
    mid = time.perf_counter()
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    end = time.perf_counter()
    return dict(body_tokens=len(body(tok, message)), utf8=len(raw), gzip9=len(compressed),
                encode_ms=(mid-t)*1000, gzip_ms=(end-mid)*1000)


def request(proc, log, tok, user, limit, order=None):
    ids = chat(tok, user)
    check(len(ids) + limit <= CFG['context_window'], 'Overflow')
    proc.stdin.write(encode(dict(ids=ids, limit=limit, pure_first=order)) + b'\n')
    proc.stdin.flush()
    result = receive(proc, log)
    check(result['input_ids'] == ids, 'GPU input mismatch')
    output = result['output_ids']
    eos = output[-1] in CFG['eos']
    text = tok.decode(output[:-1] if eos else output, clean_up_tokenization_spaces=False)
    return dict(result, input_tokens=len(ids), generated_tokens=len(output), text=text,
                raw=tok.decode(output, clean_up_tokenization_spaces=False), stop='eos' if eos else 'length')


def jobs(sample):
    for pos, entry in enumerate(sample):
        for role in ('S32', 'S128', *GROUPS):
            yield pos, entry, role, ROOT / 'records' / f'{pos:03d}-{role}.json'


def comment_id(url):
    issue = 'https://github.com/wang-xijun/collab-zhaobc/issues/1'
    match = re.fullmatch(re.escape(issue) + r'#issuecomment-([1-9][0-9]*)', url or '')
    check(match, 'Require published Issue #1 smoke comment URL')
    return match[1]


def receipt(url):
    path = ROOT / f'comment-{comment_id(url)}.json'
    result = read(path)
    check(sha(path) == read(path.with_suffix('.sha256')) and result['url'] == url
          and result['author'] == 'cypressvillage' and result['verified'] is True
          and result['manifest'] == sha(ROOT / 'manifest.json')
          and result['audit'] == sha(ROOT / 'smoke' / 'audit.json')
          and result['verifier'] == sha(CODE / 'run.py')
          and re.fullmatch('[0-9a-f]{64}', result['body_sha256']), 'Comment receipt mismatch')
    return result


def confirm_comment(url, token):
    import requests
    cid = comment_id(url)
    check(token, 'Need read access to private Issue via GH_TOKEN or GITHUB_TOKEN')
    api = 'https://api.github.com/repos/wang-xijun/collab-zhaobc/issues/'
    with requests.get(api+'comments/'+cid, headers={'Authorization': 'Bearer '+token},
                      timeout=20, allow_redirects=False) as response:
        check(response.status_code == 200, f'GitHub status {response.status_code}')
        comment = response.json()
    stamp = datetime.fromisoformat(comment['created_at'].replace('Z', '+00:00')).timestamp()
    last = max(read(p)['finished'] for p in (ROOT / 'records').glob('00?-*.json'))
    check(comment['html_url'] == url and comment['issue_url'] == api+'1'
          and comment['user']['login'].lower() == 'cypressvillage' and stamp >= int(last), 'Comment provenance')
    text = re.sub(r'\s+', '', comment['body'].lower())
    check('hotpotqa' in text and '10题' in text and '抽查' in text and '完成' in text
          and re.search(r'(原文|输入).{0,15}(无|未|没有)截断', text) and '无解析异常' in text
          and not re.search(r'未完成|未通过|失败|暂停', text), 'Not a completed HotpotQA smoke update')
    result = dict(url=url, created_at=comment['created_at'], author=comment['user']['login'].lower(),
                  body_sha256=hashlib.sha256(comment['body'].encode()).hexdigest(), verified=True,
                  audit=sha(ROOT / 'smoke' / 'audit.json'), manifest=sha(ROOT / 'manifest.json'),
                  verifier=sha(CODE / 'run.py'))
    path = ROOT / f'comment-{cid}.json'
    save(path, result)
    save(path.with_suffix('.sha256'), sha(path))
    print('Verified', path, sha(path))


def user_confirmation(path):
    """Explicit first-party statement, never represented as a GitHub API receipt."""
    record = read(path)
    check(record['source'] == 'user_confirmation' and record['api_verified'] is False
          and record['comment_url'] is None and record['user'] == 'CypressVillage'
          and record['issue'] == 'https://github.com/wang-xijun/collab-zhaobc/issues/1'
          and record['published_by_user'] is True and record['statement'].strip()
          and record['audit'] == sha(ROOT / 'smoke/audit.json')
          and record['manifest'] == sha(ROOT / 'manifest.json'), 'Invalid manual confirmation')
    confirmed = datetime.fromisoformat(record['confirmed_at'])
    last = max(read(p)['finished'] for p in (ROOT / 'records').glob('00?-*.json'))
    check(confirmed.tzinfo and last < confirmed.timestamp() <= time.time(), 'Confirmation time')
    save(ROOT / 'user-confirmation.sha256', sha(path))
    return dict(record, record_sha256=sha(path))


def run(tok, rows, sample, url=None, manual=None):
    from longbench.audit import audit, validate_sample, verify_existing

    (ROOT / 'records').mkdir(exist_ok=True)
    sources = [CODE / 'run.py', CODE / 'worker.py', CODE / 'protocol.json', Path('uv.lock'),
               Path('data_collection/inspection_sender.py'), Path('data_collection/inspection_sender_worker.py')]
    identity = dict(manifest=sha(ROOT / 'manifest.json'), sources={str(p): sha(p) for p in sources})
    if not (ROOT / 'identity.json').exists():
        save(ROOT / 'identity.json', identity)
    validate_sample(rows)
    pending = []
    summaries = {}
    for job in jobs(sample):
        path = job[-1]
        staged = path.with_suffix('.pending')
        check(not (staged.exists() and path.exists()), f'Conflicting record {path}')
        candidate = staged if staged.exists() else path
        if candidate.exists():
            check(not pending, 'Non-contiguous checkpoint')
            verify_existing(tok, rows, job, read(candidate), summaries)
            if candidate == staged:
                save(path.with_suffix('.sha256'), sha(staged))
                staged.replace(path)
            check(sha(path) == read(path.with_suffix('.sha256')), f'Damaged: {path}')
        else:
            check(not path.with_suffix('.sha256').exists(), f'Missing record {path}')
            pending.append(job)
    confirmation = None
    if len(sample) == 100:
        check((ROOT / 'smoke' / 'audit.json').is_file(), 'Missing smoke audit')
        audit('smoke', require_pass=True)
        check(bool(manual) != bool(url), 'Specify exactly one handoff source')
        confirmation = user_confirmation(manual) if manual else receipt(url)
    print('pending', len(pending), flush=True)
    if not pending:
        return
    check(not sp.check_output(['git', 'status', '--short', '--', 'longbench', *map(str, sources)]),
          'Commit the exact inference and audit sources before running')
    check(monitor() > 32 * 1024**2, 'Insufficient free memory')
    for name, value in (WEIGHTS | METADATA).items():
        check(sha(SNAPSHOT / name) == value, name)
    attempt = uuid.uuid4().hex
    folder = ROOT / 'attempts' / attempt
    folder.mkdir(parents=True)
    cmd = command()
    save(folder / 'run.json', dict(start=time.time(), command=cmd, count=len(sample), identity=identity,
                                   confirmation=confirmation, audit_sha256=sha(CODE / 'audit.py'),
                                   commit=sp.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                                   status=sp.check_output(['git', 'status', '--short'], text=True)))
    env = {k: v for k, v in os.environ.items() if k not in ('GH_TOKEN', 'GITHUB_TOKEN')}
    with (folder / 'worker.log').open('wb') as log, sp.Popen(
            cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log, env=env) as proc:
        try:
            save(folder / 'loaded.json', receive(proc, log))
            for pos, entry, role, path in pending:
                monitor()
                r = rows[entry['index']]
                if role.startswith('S'):
                    n = int(role[1:])
                    result = request(proc, log, tok, sender(r['context'], n), n, (pos + (n == 128)) % 2 == 0)
                else:
                    message = None
                    if role == 'G1':
                        message = r['context']
                    elif role == 'G2':
                        message = rows[entry['mismatch']]['context']
                    elif role in ('G3', 'G4'):
                        n = CFG['summary_budgets'][int(role[1])-3]
                        message = read(path.with_name(f'{pos:03d}-S{n}.json'))['text']
                    result = request(proc, log, tok, receiver(r['input'], message), CFG['answer_budget'])
                    result.update(payload(tok, message))
                    result['prefix_tokens'] = result['input_tokens'] - len(chat(tok, receiver(r['input'], None)))
                record = dict(result, position=pos, role=role, attempt=attempt, finished=time.time(), **entry)
                data = encode(record) + b'\n'
                staged = path.with_suffix('.pending')
                save(staged, data)
                save(path.with_suffix('.sha256'), hashlib.sha256(data).hexdigest())
                staged.replace(path)
                print(path.name, result['input_tokens'], result['generated_tokens'], round(result['total_ms']), flush=True)
        finally:
            proc.stdin.close()
        check(proc.wait() == 0, 'GPU worker failed')
    monitor()
    save(folder / 'done.json', dict(end=time.time(), new_records=len(pending)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'smoke', 'verify-comment', 'full'])
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--issue-comment-url')
    source.add_argument('--user-confirmation', type=Path)
    args = parser.parse_args()
    gh = os.environ.pop('GH_TOKEN', None)
    github = os.environ.pop('GITHUB_TOKEN', None)
    with (ROOT / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'verify-comment':
            from longbench.audit import audit
            audit('smoke', require_pass=True)
            confirm_comment(args.issue_comment_url, gh or github)
            return
        del gh, github
        tok = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
        rows, sample = prepare(tok)
        if args.mode != 'prepare':
            run(tok, rows, sample[:10] if args.mode == 'smoke' else sample, args.issue_comment_url,
                args.user_confirmation)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if ROOT.exists():
            with (ROOT / 'errors.jsonl').open('ab') as out:
                out.write(encode(dict(time=time.time(), error=traceback.format_exc())) + b'\n')
        raise
