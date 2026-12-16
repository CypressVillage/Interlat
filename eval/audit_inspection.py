"""Independent offline audit of GB10 inspection artifacts; no inference or ETO reads."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer


ROOT = Path('data/runs/room_inspection_local_20261215')
ARCHIVE = Path('data/runs/information_asymmetry_local_20261207/receiver_full')
STEP = Path('data/runs/step0_a100_20261203')
ROOMS = Path('outputs/inspection/rooms.jsonl')
TEMPLATE = Path('data_collection/blind_summary.txt')
REV = 'a09a35458c702b33eeacc393d103063234e8bc28'
IMAGE = 'sha256:febfb971c7352570fc445c466ebd6ffc9d896024958e544a60f2137fd85856b1'
ROOM_SHA = '3b5d767b63951d7433f51604a146ffa07e12891cc9afc2afee76899d2577111c'
TEMPLATE_SHA = '65170bbbf2df19234134a585be01390ab5493c12d4737a090e9724fe137a36e5'
TASK_SHA = '43cfa3674661e3b7a87ee812ac583c9b5fcf1f3852a6de0cdbb6ba23fc67cfe0'
MAP_SHA = '142c0671ce2740ed8504b83fecbed09431c48e7001e4435148f7fa6d307bd778'
WRAPPER = 'Prior room inspection log (collected before the task):\n{message}\nEnd of room inspection log.'
EOS = (151645, 151643)
ALL = [f'seen_{i:03d}' for i in range(140)]
PILOT = [ALL[i] for i in (0, 6, 7, 9, 14, 19, 44, 51, 52, 55, 86, 93, 96, 107, 110, 112, 130, 131, 132, 138)]
ARMS = ('log', 'inventory', 'inventory_mismatched', 'summary32', 'summary128')
# Experiment A, not the earlier A100 evaluation. Hash the ordered episode bytes too:
# its original complete.json only covers summary.json.
BASELINES = {
    'base': (53, '7b5f89f45ce070610e0d7a36a3fecf41d81892ff80f828e452017a4ae3cece05',
             'dace9aef9bd8aeceabc3069613f76621330a8ec696221aec49d61d14db9fdc1f'),
    'finetuned': (107, '2180a50aa0601be17dc19f1f02abb4bbe8da5d677f45a54fc56392c80d441d48',
                  '9093e74a228e2e323add85ffdb254ff9d9bd63164cd59f169353785dded85e57'),
}
BASE_SHARDS = ['a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7',
               'f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185',
               '8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5',
               '1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd']


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def fields(data, expected, where):
    for key, value in expected.items():
        require(key in data and data[key] == value, f'{where}: {key}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_sha(data):
    return sha(json.dumps(data, sort_keys=True, separators=(',', ':')).encode())


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path, expected=None):
    data = path.read_bytes()
    require(expected is None or sha(data) == expected, f'{path}: sha256')
    return json.loads(data)


def indexed(path, ids, expected):
    data = path.read_bytes()
    require(sha(data) == expected, f'{path}: sha256')
    records = [json.loads(s) for s in data.splitlines()]
    require([x['id'] for x in records] == ids, f'{path}: cohort/order')
    return {row['id']: row for row in records}


def baseline(name, tasks):
    wins, config_hash, episodes_hash = BASELINES[name]
    folder = ARCHIVE / name / 'no_comm'
    cfg = read(folder / 'config.json', config_hash)
    records = hashlib.sha256()
    successes = 0
    for key in ALL:
        raw = (folder / key / 'episode.json').read_bytes()
        records.update(raw)
        row = json.loads(raw)
        fields(row, dict(id=key, initial_messages=tasks[key]['messages']), folder / key)
        successes += row['success']
    require(records.hexdigest() == episodes_hash and successes == wins, folder)
    done = read(folder / 'complete.json')
    fields(read(folder / 'summary.json', done['summary_sha256']), dict(episodes=140, successes=wins), folder)
    saved = read(ARCHIVE / name / 'mismatched/config.json')['sender_plans']
    mapping = saved['mapping']
    require(saved['mismatch_seed'] == 42 and json_sha(mapping) == MAP_SHA, 'Experiment A mapping')
    return cfg, mapping


def checkpoint(name, cfg):
    path = Path(cfg['inference']['model_path'])
    if name == 'base':
        require(path.name == REV, path)
        expected = {f'model-{i:05d}-of-00004.safetensors': h for i, h in enumerate(BASE_SHARDS, 1)}
    else:
        folder = STEP / 'receiver_train/full_seed0'
        require(path == (folder / 'receiver_step0_frozen').resolve(), path)
        source = read(folder / 'source-complete-5302.json',
                      '1d45c6853f7d8a3e3a6599f4fb2d505e55d30f3e56fad1107d2c8dddd16374a8')
        require(source['best_update'] == 5302, 'wrong checkpoint')
        manifest = (folder / 'receiver_step0_frozen.sha256').read_bytes()
        require(sha(manifest) == 'ae8f584928ec48b911b4322126e23d5e0d28231983a7bcde74aa0cacffc3c7ce', '5302 manifest')
        expected = {Path(k).name: h for h, k in (s.split() for s in manifest.decode().splitlines())
                    if k.endswith('.safetensors')}
    actual = {p.name: file_sha(p) for p in path.glob('*.safetensors')}
    require(actual == expected, f'{path}: weight bytes')
    for k, h in cfg['checkpoint_metadata'].items():
        require(file_sha(path / k) == h, path / k)
    return actual, Tokenizer.from_file(str(path / 'tokenizer.json'))


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def chat(tok, messages):
    # Independent rendering for this locked Qwen2.5 revision, no tools or examples.
    text = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return encode(tok, text + '<|im_start|>assistant\n')


def valid_tokens(tok, tokens, limit, where):
    require(0 < len(tokens) <= limit and all(type(i) is int and tok.id_to_token(i) is not None
            for i in tokens) and not set(tokens[:-1]).intersection(EOS), f'{where}: token stream')
    return tokens[-1] in EOS


def positive(row, keys, where):
    for key in keys:
        x = row[key]
        require(type(x) in (float, int) and math.isfinite(x) and x > 0, f'{where}: {key}')


def sender_row(row, log, limit, template, tok):
    key = row['id']
    prompt = template.format(log=log, limit=limit)
    ids = chat(tok, [{'role': 'system', 'content': 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'},
                     {'role': 'user', 'content': prompt}])
    tokens = row['token_ids']
    eos = valid_tokens(tok, tokens, limit, key)
    require(eos or len(tokens) == limit, f'{key}: early stop without EOS')
    text = tok.decode(tokens[:-1] if eos else tokens, skip_special_tokens=False)
    raw = text.encode()
    fields(row, dict(limit=limit, input_ids=ids, input_tokens=len(ids), input_ids_sha256=json_sha(ids),
                     log_sha256=sha(log.encode()), log_tokens=len(encode(tok, log)), generated_tokens=len(tokens),
                     stop_reason='eos' if eos else 'length', text=text, text_sha256=sha(raw),
                     message_tokens=len(encode(tok, text)), utf8_bytes=len(raw),
                     gzip_bytes=len(gzip.compress(raw, compresslevel=9, mtime=0))), key)
    t = row['timing']
    positive(t, ['pure_prefill_ms', 'prefill_ms', 'total_ms', 'decode_ms'], key)
    require(math.isclose(t['prefill_ms'] + t['decode_ms'], t['total_ms']), f'{key}: decode')


def sender_attempt(folder, logs, cfg, checkpoint_path):
    run = read(folder / 'run.json')
    require(read(folder / 'logs.json', run['logs_sha256']) == logs, f'{folder}: worker input')
    fields(run, read(folder / 'launch.json'), folder)
    positive(run, ['model_load_ms', 'warmup_ms', 'ready_elapsed_ms'], folder)
    require(run['ready_elapsed_ms'] >= run['model_load_ms'] + run['warmup_ms'], folder)
    cmd = run['command']
    targets = {'/worker.py': Path('data_collection/inspection_sender_worker.py'), '/blind_summary.txt': TEMPLATE}
    targets.update({'/model/' + k: checkpoint_path / k for k in cfg['metadata'] | cfg['weights']})
    mounts = {f'type=bind,source={p.resolve()},target={name},readonly' for name, p in targets.items()}
    require({cmd[i+1] for i, arg in enumerate(cmd) if arg == '--mount'} == mounts and
            '--network=none' in cmd and not any(a.startswith(('-v', '--volume', '--mount=')) for a in cmd)
            and cmd[-2:] == ['/worker.py', str(cfg['limit'])] and cfg['image'] in cmd
            and not any('seen_' in a or 'game.tw-pddl' in a for a in cmd), f'{folder}: worker isolation')


def sender(folder, ids, rooms, limit, weights, base, tok):
    done = read(folder / 'complete.json')
    require(done['count'] == len(ids), folder)
    cfg = read(folder / 'config.json', done['config_sha256'])
    fields(cfg, dict(ids=ids, limit=limit, model_revision=REV, dtype='bfloat16', seed=0,
                     attention='sdpa', batch_size=1, concurrency=1, prefix_cache=False, image=IMAGE,
                     template_sha256=TEMPLATE_SHA, rooms_sha256=ROOM_SHA, weights=weights,
                     metadata=base['checkpoint_metadata']), folder)
    fields(cfg['generation'], dict(do_sample=False, num_beams=1, repetition_penalty=1.05,
           eos_token_id=list(EOS), max_new_tokens=limit, selection='argmax_after_repetition_penalty'), folder)
    for file in ('inspection_sender.py', 'inspection_sender_worker.py'):
        require(file_sha(Path('data_collection') / file) == cfg['code'][file], file)
    rows = indexed(folder / 'summaries.jsonl', ids, done['summaries_sha256'])
    require({p.stem for p in (folder / 'records').glob('*.json')} == set(ids), folder)
    template = TEMPLATE.read_text().rstrip('\n')
    previous = set()
    for key, row in rows.items():
        require(read(folder / 'records' / f'{key}.json') == row, folder / key)
        sender_row(row, rooms[key]['log'], limit, template, tok)
        attempt = row['attempt']
        require(re.fullmatch('[a-f0-9]{32}', attempt), f'{key}: attempt')
        if attempt not in previous:
            previous.add(attempt)
            remaining = [rooms[k]['log'] for k in ids[ids.index(key):]]
            sender_attempt(folder / 'attempts' / attempt, remaining, cfg, Path(base['inference']['model_path']))
            offset = 0
            current = attempt
        require(current == attempt and row['pure_first'] is (offset % 2 == 0), f'{key}: run order')
        offset += 1
    return rows, done['summaries_sha256']


def cuda_event(t, events):
    require(re.fullmatch('inspect_[a-f0-9]{32}', t['rid']), 'invalid request id')
    trace = read(events / (t['rid'] + '.json'))
    n = t['generated_tokens']
    fields(trace, dict(rid=t['rid'], generated=n, extended=t['input_tokens'] - t['cached_tokens'],
                       model_ms=t['model_ms']), t['rid'])
    steps = trace['forward_steps_ms']
    require(n <= len(steps) <= n + 1 and all(math.isfinite(v) and v > 0 for v in steps), t['rid'])
    fields(t, dict(prefill_ms=steps[0], forward_ms=sum(steps[:n]), overlap_ms=sum(steps[n:])), t['rid'])


def receiver_timing(record, rids, events):
    key = record['id']
    times = []
    for i, turn in enumerate(record['turns']):
        t = turn['timing']
        cuda_event(t, events)
        require(t['rid'] and t['rid'] not in rids, f'{key}: duplicate request')
        rids.add(t['rid'])
        fields(t, dict(input_tokens=len(turn['input_ids']), generated_tokens=len(turn['token_ids'])), key)
        positive(t, ['model_ms', 'forward_ms', 'http_ms', 'server_ms', 'prefill_ms'], key)
        require(0 <= t['cached_tokens'] < t['input_tokens'] and math.isfinite(t['overlap_ms'])
                and t['overlap_ms'] >= 0, f'{key}: cache/overlap')
        require(t['forward_ms'] <= t['model_ms'] + .01 and t['model_ms'] <= t['server_ms'] + 1
                and t['server_ms'] <= t['http_ms'] + 1,
                f'{key}: inconsistent CUDA times')
        if i == 0:
            require(re.fullmatch('[a-f0-9]{32}', t['cache_key']) and t['cache_key'] not in rids,
                    f'{key}: reused cache namespace')
            rids.add(t['cache_key'])
            require(t['cached_tokens'] == 0, f'{key}: first-turn prefix cache hit')
            if t['ttft_ms'] is not None:
                positive(t, ['ttft_ms'], key)
                require(t['prefill_ms'] <= t['ttft_ms'] <= t['http_ms'], f'{key}: TTFT')
        else:
            require(t['cache_key'] == times[0]['cache_key'], f'{key}: changed cache namespace')
            require(t['ttft_ms'] is None, f'{key}: unexpected TTFT')
        times.append(t)
    total = record['timing']
    fields(total, dict(first_input_tokens=times[0]['input_tokens'], first_prefill_ms=times[0]['prefill_ms'],
                       first_ttft_ms=times[0]['ttft_ms']), key)
    positive(total, ['episode_ms', 'env_ms'], key)
    for k in ('input_tokens', 'generated_tokens', 'model_ms', 'http_ms', 'server_ms', 'forward_ms', 'overlap_ms'):
        require(math.isclose(total[k], sum(t[k] for t in times), abs_tol=.001), f'{key}: total {k}')
    require(math.isclose(total['env_ms'], sum(total['env_parts_ms'].values()))
            and math.isclose(total['episode_ms'], record['seconds'] * 1000), f'{key}: wall time')
    require(total['episode_ms'] + .1 >= total['env_ms'] + total['http_ms'], f'{key}: episode time')


def episode(record, row, arm, source, message, tok, rids, events):
    key = row['id']
    initial = [dict(m) for m in row['messages']]
    initial[-1]['content'] += '\n\n' + WRAPPER.format(message=message)
    fields(record, dict(id=key, initial_messages=initial, source_id=source, communication=arm,
                        message_sha256=sha(message.encode()), protocol='single-action-line-v2'), key)
    n = record['n_steps']
    reason = record['reason']
    failed_parse = reason in ('parse_error', 'max_tokens')
    require(reason in ('won', 'done_not_won', 'max_steps', 'parse_error', 'max_tokens')
            and record['success'] is (reason == 'won') and (reason != 'max_steps' or n == 20)
            and 1 <= len(record['turns']) == n + int(failed_parse) <= 20, f'{key}: termination')
    require(all(len(record[k]) == n for k in ('outputs', 'actions', 'observations', 'admissible'))
            and all(type(x) is bool for x in record['admissible']), f'{key}: trajectory length')
    history = initial.copy()
    for i, turn in enumerate(record['turns']):
        tokens = turn['token_ids']
        eos = valid_tokens(tok, tokens, 512, key)
        raw = tok.decode(tokens, skip_special_tokens=True)
        ids = chat(tok, history)
        require(len(ids) + 512 <= 32768, f'{key}: context limit')
        fields(turn, dict(input_ids=ids, raw_output=raw, generated_tokens=len(tokens), ended_eos=eos), f'{key}:{i}')
        match = re.search(r'^[ \t]*Action:[ \t]*([^\r\n]*)', raw, re.M)
        complete = match is not None and (match.end() < len(raw) or eos)
        stop = 'eos' if eos else ('action_line' if complete else 'max_tokens')
        require(turn['stop_reason'] == stop and (stop != 'max_tokens' or len(tokens) == 512), f'{key}: stop')
        action = match[1].strip(' \t`') if complete else ''
        if not action:
            require(i == n and reason == ('max_tokens' if stop == 'max_tokens' else 'parse_error'), f'{key}: parse')
            continue
        output = raw[:match.end()].rstrip()
        require(i < n and action == record['actions'][i] and output == record['outputs'][i], f'{key}: action')
        history.extend([{'role': 'assistant', 'content': output},
                        {'role': 'user', 'content': 'Observation: ' + record['observations'][i]}])
    receiver_timing(record, rids, events)


def replay(record, row):
    """Optional real environment verification without ever loading an LLM."""
    from alfworld_utils import make_plain_tw_env

    env = make_plain_tw_env(row['game_file'])
    try:
        state = env.reset()
        result = None
        for i, action in enumerate(record['actions']):
            require(result is None, 'action after terminal state')
            require(record['admissible'][i] == (action in state['admissible_commands']), 'admissibility')
            state, _, done = env.step(action)
            feedback = state['feedback']
            if feedback.startswith('You arrive at loc '):
                feedback = feedback.partition('. ')[2]
            require(feedback == record['observations'][i], f'observation {i}')
            result = 'won' if state['won'] else ('done_not_won' if done else None)
        expected = record['reason'] if record['reason'] in ('won', 'done_not_won') else None
        require(result == expected, 'environment result')
    finally:
        env.close()


def recount(records, tasks):
    counts, wins = Counter(), Counter()
    for rec in records:
        family = Path(tasks[rec['id']]['game_file']).parent.parent.name.split('-')[0]
        counts[family] += 1
        wins[family] += rec['success']
    n = len(records)
    steps = sum(r['n_steps'] for r in records)
    return dict(episodes=n, successes=sum(wins.values()), success_rate=sum(wins.values()) / n,
                mean_steps=steps / n, executed_actions=steps, errors=0,
                admissible_actions=sum(sum(r['admissible']) for r in records),
                reasons=dict(Counter(r['reason'] for r in records)), elapsed_s=sum(r['seconds'] for r in records),
                by_task_type={k: dict(episodes=v, successes=wins[k], success_rate=wins[k]/v)
                              for k, v in counts.items()})


def receiver_attempt(root, attempt, cfg):
    require(re.fullmatch('[a-f0-9]{32}', attempt), 'invalid receiver attempt')
    path = root / 'attempts' / attempt
    info = read(path / 'server_info.json')
    for key, value in cfg['inference'].items():
        if key not in ('engine', 'url'):
            require(info.get(key) == value, f'{path}: server {key}')
    fields(info, dict(max_running_requests=1, stream_interval=1, disable_cuda_graph=True,
                      disable_radix_cache=False, incremental_streaming_output=False), path)
    cmd = read(path / 'server_command.json')
    require(IMAGE in cmd and (path / 'server.log').is_file(), path)
    for arg, value in [('--model-path', info['model_path']), ('--tokenizer-path', info['tokenizer_path']),
                       ('--dtype', 'bfloat16'), ('--random-seed', '0'), ('--max-running-requests', '1')]:
        require(cmd[cmd.index(arg) + 1] == value, f'{path}: {arg}')
    warmup = read(path / 'warmup.json')
    positive(warmup, ['startup_s', 'client_setup_and_warmup_s'], path)
    requests = warmup['requests']
    require(len(requests) == 2 and len({t['rid'] for t in requests}) == 2, f'{path}: warmup')
    for t in requests:
        require(t['cached_tokens'] == 0, f'{path}: warmup cache')
        cuda_event(t, root / 'cuda_events')


def arm_audit(folder, ids, tasks, rooms, mapping, base, weights, summaries, tok, rids, do_replay):
    stage, receiver, arm = folder.parts[-3:]
    marker = read(folder / 'complete.json')
    cfg = read(folder / 'config.json', marker['config_sha256'])
    rows, digest = summaries.get(arm, (None, None))
    fields(cfg, dict(receiver=receiver, stage=stage, ids=ids, scope=stage + ' valid_seen', communication=arm,
                     rooms_sha256=ROOM_SHA, template_sha256=TEMPLATE_SHA, data_sha256=TASK_SHA,
                     mapping=mapping, mapping_sha256=MAP_SHA, mismatch_seed=42, wrapper=WRAPPER,
                     weights_sha256=weights, summaries_sha256=digest, image=IMAGE), folder)
    fields(cfg, {k: base[k] for k in ('settings', 'protocol', 'config_sha256', 'validation_sha256',
                                     'versions', 'checkpoint_metadata')}, folder)
    fields(cfg['inference'], {k: v for k, v in base['inference'].items() if k != 'url'}, folder)
    require(re.fullmatch('[0-9a-f]{40}', cfg['git_commit']), folder / 'config.json')
    needed = set(base['code']) | {'eval/inspection_timing.py', 'eval/inspection_probe/sitecustomize.py',
                                  'eval/room_inspection.py', 'eval/run_room_inspection_local.py', 'uv.lock'}
    require(needed <= cfg['code'].keys(), f'{folder}: incomplete code manifest')
    for name, expected in cfg['code'].items():
        path = Path(name)
        require(path.suffix in ('.py', '.lock') and path.resolve().is_relative_to(Path.cwd())
                and file_sha(path) == expected, f'{folder}: code drift: {name}')
    require(marker['episodes'] == len(ids) and set(marker['episode_sha256']) == set(ids)
            and {p.parent.name for p in folder.glob('seen_*/episode.json')} == set(ids), folder)
    records = []
    attempts = set()
    for key in ids:
        checksum = marker['episode_sha256'][key]
        fields(read(folder / key / 'episode.sha256.json'), dict(sha256=checksum), folder / key)
        record = read(folder / key / 'episode.json', checksum)
        if record['attempt'] not in attempts:
            receiver_attempt(folder.parent, record['attempt'], cfg)
            attempts.add(record['attempt'])
        source = mapping[key] if arm == 'inventory_mismatched' else key
        message = rows[key]['text'] if rows else rooms[source]['log' if arm == 'log' else 'inventory']
        try:
            episode(record, tasks[key], arm, source, message, tok, rids, folder.parent / 'cuda_events')
            if do_replay:
                replay(record, tasks[key])
        except Exception as exc:
            raise ValueError(f'{folder}/{key}: {exc}') from exc
        records.append(record)
    summary = recount(records, tasks)
    summary.update(communication=arm, scope=cfg['scope'])
    fields(read(folder / 'summary.json', marker['summary_sha256']), summary, folder)
    require(len(summary['by_task_type']) == 6, f'{folder}: missing task family')
    if stage == 'pilot':
        require(not {'parse_error', 'max_tokens'}.intersection(summary['reasons']),
                f'{folder}: pilot action/length anomaly; inspect before full evaluation')
    summary['missing_ttft'] = sum(r['timing']['first_ttft_ms'] is None for r in records)
    summary['attempts'] = sorted(attempts)
    summary['max_prompt_tokens'] = max(len(t['input_ids']) for r in records for t in r['turns'])
    summary['recovered_exceptions'] = sorted(p.parent.name for p in folder.glob('seen_*/execution_error.json'))
    return summary


def receipts(stage):
    paths = [f'{name}/{arm}/complete.json' for name in BASELINES for arm in ARMS]
    paths += ['sender/32/complete.json', 'sender/128/complete.json']
    return {k: file_sha(stage / k) for k in paths}


def audit(stage, do_replay=False):
    ids = PILOT if stage.name == 'pilot' else ALL
    hashes = receipts(stage)
    tasks = indexed(STEP / 'valid_seen.jsonl', ALL, TASK_SHA)
    rooms = indexed(ROOMS, ALL, ROOM_SHA)
    require(file_sha(TEMPLATE) == TEMPLATE_SHA, TEMPLATE)
    for key, task in tasks.items():
        game = Path(task['game_file']).resolve()
        require(task['split'] == 'valid_seen' and task['receiver_prompt_version'] == 'eto-actions-v2'
                and game.is_relative_to(Path('data/json_2.1.1/valid_seen').resolve())
                and file_sha(game) == task['game_sha256'], key)
    report = dict(stage=stage.name, environment_replayed=do_replay, complete_sha256=hashes,
                  rooms_sha256=ROOM_SHA, template_sha256=TEMPLATE_SHA, data_sha256=TASK_SHA,
                  mapping_sha256=MAP_SHA, audit_sha256=file_sha(Path(__file__)), arms={}, sender={},
                  baselines={name: v[0] for name, v in BASELINES.items()}, weights={})
    rids = set()
    summaries = {}
    for name in ('base', 'finetuned'):
        base, mapping = baseline(name, tasks)
        weights, tok = checkpoint(name, base)
        report['weights'][name] = weights
        if name == 'base':
            for limit in (32, 128):
                arm = f'summary{limit}'
                summaries[arm] = sender(stage / 'sender' / str(limit), ids, rooms, limit, weights, base, tok)
                rows, digest = summaries[arm]
                report['sender'][arm] = dict(summaries_sha256=digest, count=len(rows),
                    stops=dict(Counter(r['stop_reason'] for r in rows.values())))
        for arm in ARMS:
            label = f'{name}/{arm}'
            report['arms'][label] = arm_audit(stage / label, ids, tasks, rooms, mapping, base,
                                               weights, summaries, tok, rids, do_replay)
            print('verified', label, flush=True)
    require(receipts(stage) == hashes, 'Completion markers changed during audit')
    report.update(episodes=sum(v['episodes'] for v in report['arms'].values()),
                  summaries=sum(v['count'] for v in report['sender'].values()), passed=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['pilot', 'full'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--replay', action='store_true', help='also replay every action in TextWorld on CPU')
    args = parser.parse_args()
    stage = args.root / args.stage
    path = stage / 'audit.json'
    # Never let a previous pass survive a failed or interrupted re-audit.
    path.unlink(missing_ok=True)
    report = audit(stage, args.replay)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)
    print(path, report['episodes'], 'episodes,', report['summaries'], 'summaries')


if __name__ == '__main__':
    main()
