"""Generate and verify task-blind summaries. Run from code/ with --out STAGE/sender."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import uuid

from data_collection import inspection_sender_worker as worker


ROOT = Path(__file__).resolve().parents[1]
ROOMS = ROOT / 'outputs/inspection/rooms.jsonl'
TEMPLATE = ROOT / 'data_collection/blind_summary.txt'
ROOM_SHA = '3b5d767b63951d7433f51604a146ffa07e12891cc9afc2afee76899d2577111c'
TEMPLATE_SHA = '65170bbbf2df19234134a585be01390ab5493c12d4737a090e9724fe137a36e5'
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
SNAPSHOT = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots' / REVISION
IMAGE = 'sha256:febfb971c7352570fc445c466ebd6ffc9d896024958e544a60f2137fd85856b1'
WEIGHTS = {
    'model-00001-of-00004.safetensors': 'a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7',
    'model-00002-of-00004.safetensors': 'f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185',
    'model-00003-of-00004.safetensors': '8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5',
    'model-00004-of-00004.safetensors': '1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd',
}
METADATA = {
    'config.json': '7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c',
    'generation_config.json': '3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f',
    'model.safetensors.index.json': '624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028',
    'tokenizer_config.json': '5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583',
    'tokenizer.json': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
    'merges.txt': '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()


def save(path, obj):
    data = obj if isinstance(obj, bytes) else encode(obj) + b'\n'
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing artifact differs: {path}')
        return
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def cohort(ids):
    if sha(ROOMS) != ROOM_SHA or sha(TEMPLATE) != TEMPLATE_SHA:
        raise ValueError('Unexpected room inspection data or template')
    rows = [json.loads(line) for line in ROOMS.read_text().splitlines()]
    if [r['id'] for r in rows] != [f'seen_{i:03d}' for i in range(140)]:
        raise ValueError('Unexpected cohort order')
    if ids is not None and (len(ids) != 20 or len(set(ids)) != 20
                            or not set(ids) <= {r['id'] for r in rows}):
        raise ValueError('Specify 20 unique pilot IDs or omit --ids for all 140')
    return {r['id']: r['log'] for r in rows if ids is None or r['id'] in ids}


def configuration(logs, limit, versions):
    return dict(ids=list(logs), limit=limit, rooms_sha256=ROOM_SHA, template_sha256=TEMPLATE_SHA,
                model=MODEL, model_revision=REVISION, weights=WEIGHTS, metadata=METADATA,
                dtype='bfloat16', attention='sdpa', seed=0, batch_size=1, concurrency=1,
                prefix_cache=False, image=IMAGE, versions=versions,
                code={p.name: sha(p) for p in (Path(__file__), Path(worker.__file__))},
                generation=dict(do_sample=False, num_beams=1, repetition_penalty=worker.PENALTY,
                                eos_token_id=list(worker.EOS), max_new_tokens=limit,
                                selection='argmax_after_repetition_penalty'),
                reference='Experiment A full_sender_source.py:177, generation_config.json',
                timing='Synchronized wall ms; two fresh forwards on identical templated log. '
                       'Decode includes first selection and subsequent cached steps. '
                       'Excludes loading, two warmups, tokenization, input transfer and detokenization.')


def command(limit):
    cmd = ['docker', 'run', '--rm', '--pull=never', '-i', '--network=none', '--gpus', 'all',
           '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=4']
    mounts = {'/worker.py': Path(worker.__file__), '/blind_summary.txt': TEMPLATE}
    mounts.update({'/model/' + name: SNAPSHOT / name for name in WEIGHTS | METADATA})
    for target, source in mounts.items():
        cmd.extend(['--mount', f'type=bind,source={source.resolve(strict=True)},target={target},readonly'])
    return cmd + [IMAGE, 'uv', 'run', '--no-project', '--offline', '--python', '/usr/bin/python3.12',
                  'python', '-u', '/worker.py', str(limit)]


def record(key, log, limit, tok, raw, attempt):
    ids = worker.prompt_ids(tok, TEMPLATE.read_text(), log, limit)
    tokens = raw['token_ids']
    if (raw['log_sha256'] != worker.digest(log.encode()) or raw['input_ids'] != ids
            or not tokens or len(tokens) > limit or any(type(t) is not int or t < 0 for t in tokens)
            or any(t in worker.EOS for t in tokens[:-1])
            or (tokens[-1] not in worker.EOS and len(tokens) != limit)):
        raise ValueError(f'Invalid input or output sequence: {key}')
    timing = raw['timing']
    if (not all(0 < timing[k] < math.inf for k in ('pure_prefill_ms', 'prefill_ms', 'decode_ms', 'total_ms'))
            or not math.isclose(timing['prefill_ms'] + timing['decode_ms'], timing['total_ms'])):
        raise ValueError(f'Inconsistent timings: {key}')
    ended = tokens[-1] in worker.EOS
    text = tok.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False,
                      clean_up_tokenization_spaces=False)
    data = text.encode()
    return dict(id=key, limit=limit, attempt=attempt, text=text, input_ids=ids, input_tokens=len(ids),
                input_ids_sha256=worker.digest(encode(ids)), token_ids=tokens, generated_tokens=len(tokens),
                stop_reason='eos' if ended else 'length', log_sha256=raw['log_sha256'],
                log_tokens=len(tok.encode(log, add_special_tokens=False)), text_sha256=worker.digest(data),
                message_tokens=len(tok.encode(text, add_special_tokens=False)), utf8_bytes=len(data),
                gzip_bytes=len(gzip.compress(data, compresslevel=9, mtime=0)),
                timing=timing, pure_first=raw['pure_first'])


def run_worker(root, missing, limit, tok):
    attempt = uuid.uuid4().hex
    folder = root / 'attempts' / attempt
    folder.mkdir(parents=True)
    projection = folder / 'logs.json'
    save(projection, list(missing.values()))
    cmd = command(limit)
    info = dict(command=cmd, logs_sha256=sha(projection), invocation=sys.argv)
    save(folder / 'launch.json', info)
    start = time.perf_counter()
    keys = iter(missing)
    phases = iter(['initializing', 'loaded', 'ready'])
    phase = next(phases)
    with projection.open('rb') as stdin, subprocess.Popen(
            cmd, stdin=stdin, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith(worker.PREFIX):
                    print(line, end='', flush=True)
                    continue
                raw = json.loads(line[len(worker.PREFIX):])
                if raw['event'] != phase:
                    raise ValueError('Unexpected sender event')
                if phase != 'result':
                    info.update({k: v for k, v in raw.items() if k != 'event'})
                    info[phase + '_elapsed_ms'] = (time.perf_counter() - start) * 1000
                    if phase == 'ready':
                        save(folder / 'run.json', info)
                    phase = next(phases, 'result')
                    continue
                key = next(keys)
                item = record(key, missing[key], limit, tok, raw, attempt)
                save(root / 'records' / f'{key}.json', item)
                print(f"{limit}: {key} {item['generated_tokens']} tokens {item['stop_reason']}", flush=True)
            if proc.wait() or phase != 'result' or next(keys, None) is not None:
                raise RuntimeError('Incomplete sender execution; rerun to resume')
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def run_arm(root, logs, limit, tok, versions):
    records = root / 'records'
    records.mkdir(parents=True, exist_ok=True)
    config = root / 'config.json'
    save(config, configuration(logs, limit, versions))
    missing = {k: log for k, log in logs.items() if not (records / f'{k}.json').exists()}
    if missing:
        if (root / 'complete.json').exists() or (root / 'summaries.jsonl').exists():
            raise ValueError('Missing records in finalized arm')
        run_worker(root, missing, limit, tok)
    if {p.stem for p in records.glob('*.json')} != set(logs):
        raise ValueError('Unexpected sender record set')
    lines = []
    for key, log in logs.items():
        item = json.loads((records / f'{key}.json').read_bytes())
        if record(key, log, limit, tok, item, item['attempt']) != item:
            raise ValueError(f'Inconsistent sender record: {key}')
        lines.append(encode(item) + b'\n')
    path = root / 'summaries.jsonl'
    save(path, b''.join(lines))
    save(root / 'complete.json', dict(count=len(lines), config_sha256=sha(config), summaries_sha256=sha(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ids', nargs='+', help='20 pilot IDs; omit for the full cohort')
    args = parser.parse_args()
    logs = cohort(args.ids)
    for name, expected in (METADATA | WEIGHTS).items():
        if sha(SNAPSHOT / name) != expected:
            raise ValueError(f'Unexpected checkpoint file: {name}')
    import transformers
    import zlib
    tok = transformers.AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    versions = dict(python=sys.version, transformers=transformers.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION,
                    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    for limit in (32, 128):
        run_arm(args.out / str(limit), logs, limit, tok, versions)


if __name__ == '__main__':
    main()
