"""Read-only inputs and resumable receiver arms for the GB10 inspection pilot."""
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess

from configs.config import CODE_ROOT, load_config
from eval.compare_container_hints import load_arm, read_json
from eval.eval_text_communication import summarize
from eval.no_comm import initial_history, mapping_sha256, save_json
from eval.run_information_asymmetry_local import ARCHIVE, CONFIG, DATA_SHA, MAPPING_SHA
from utils.hashing import sha256_file


ROOT = CODE_ROOT / 'data/runs/room_inspection_local_20261215'
ROOMS = CODE_ROOT / 'outputs/inspection/rooms.jsonl'
TEMPLATE = CODE_ROOT / 'data_collection/blind_summary.txt'
ROOMS_SHA = '3b5d767b63951d7433f51604a146ffa07e12891cc9afc2afee76899d2577111c'
TEMPLATE_SHA = '65170bbbf2df19234134a585be01390ab5493c12d4737a090e9724fe137a36e5'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
IMAGE = 'sha256:febfb971c7352570fc445c466ebd6ffc9d896024958e544a60f2137fd85856b1'
ARMS = ('log', 'inventory', 'inventory_mismatched', 'summary32', 'summary128')
WRAPPER = 'Prior room inspection log (collected before the task):\n{message}\nEnd of room inspection log.'
# Within-family shortest/longest and middle quantile(s), replacing the cleaning
# median with the longest inventory. Always keep Experiment A order and mapping.
PILOT = [f'seen_{n:03d}' for n in (0, 6, 7, 9, 14, 19, 44, 51, 52, 55, 86,
                                   93, 96, 107, 110, 112, 130, 131, 132, 138)]
ALL = [f'seen_{n:03d}' for n in range(140)]
BASELINES = {'base': '7b5f89f45ce070610e0d7a36a3fecf41d81892ff80f828e452017a4ae3cece05',
             'finetuned': '2180a50aa0601be17dc19f1f02abb4bbe8da5d677f45a54fc56392c80d441d48'}


def require(ok, description):
    if not ok:
        raise ValueError(description)


def check(path, expected):
    require(sha256_file(path) == expected, f'Checksum mismatch: {path}')


def lines(path, ids):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require([r['id'] for r in rows] == ids, f'Wrong cohort or order: {path}')
    return rows


def inputs():
    # Never open the mixed ETO source. Anchor the exact prepared prompts to the
    # published input hash and both independent archived no-communication runs.
    check(CONFIG, 'e8b40921c0b781e947be7b1edd2ad846a7c84ae468063698e011dbb326d086d4')
    cfg = load_config(CONFIG)
    data = Path(cfg['data']['eval_tasks']['output_path'])
    check(data, DATA_SHA)
    check(ROOMS, ROOMS_SHA)
    check(TEMPLATE, TEMPLATE_SHA)
    rows = lines(data, ALL)
    games = Path(cfg['data']['source']['alfworld_games']) / 'valid_seen'
    for row in rows:
        game = Path(row['game_file']).resolve()
        require(row['split'] == 'valid_seen' and game.is_relative_to(games)
                and row['receiver_prompt_version'] == 'eto-actions-v2', row['id'])
        check(game, row['game_sha256'])
    archive = {}
    for name, digest in BASELINES.items():
        previous = ARCHIVE / 'receiver_full' / name
        check(previous / 'no_comm/config.json', digest)
        episodes, summary, baseline = load_arm(previous / 'no_comm', rows)
        require(summary['successes'] == (53 if name == 'base' else 107), 'Baseline changed')
        require(all(episodes[r['id']]['initial_messages'] == initial_history(r, step0=True)
                    for r in rows), 'Initial messages changed')
        check(data.with_suffix('.manifest.json'), baseline['validation_sha256'])
        for path, sha in baseline['code'].items():
            # no_comm gained container controls after Experiment A.
            check(CODE_ROOT / path, '513c4c718d4695cc956a974a5be75b60c209495979f95b2b8d771190a7680f5d'
                  if path == 'eval/no_comm.py' else sha)
        mapping = read_json(previous / 'mismatched/config.json')['sender_plans']
        require(mapping['mismatch_seed'] == 42 and mapping_sha256(mapping['mapping']) == MAPPING_SHA,
                'Changed Experiment A mismatch mapping')
        archive[name] = baseline
    return rows, {r['id']: r for r in lines(ROOMS, ALL)}, mapping['mapping'], archive


def weights(name, baseline):
    model = Path(baseline['inference']['model_path'])
    if name == 'base':
        from data_collection.inspection_sender import WEIGHTS
        require(model.name == REVISION, 'Wrong base model revision')
        expected = WEIGHTS
    else:
        marker = model.parent / 'source-complete-5302.json'
        check(marker, '1d45c6853f7d8a3e3a6599f4fb2d505e55d30f3e56fad1107d2c8dddd16374a8')
        require(read_json(marker)['best_update'] == 5302, 'Wrong update')
        manifest = model.parent / 'receiver_step0_frozen.sha256'
        check(manifest, 'ae8f584928ec48b911b4322126e23d5e0d28231983a7bcde74aa0cacffc3c7ce')
        expected = {Path(f).name: sha for sha, f in map(str.split, manifest.read_text().splitlines())
                    if f.endswith('.safetensors')}
    metadata = {p.name: sha256_file(p) for p in model.iterdir() if p.suffix in ('.json', '.txt', '.jinja')}
    require(metadata == baseline['checkpoint_metadata'], f'{name}: changed model metadata')
    require(len(expected) == 4 and set(expected) == set(read_json(model / 'model.safetensors.index.json')
                                                        ['weight_map'].values()), 'Invalid shards')
    for file, digest in expected.items():
        check(model / file, digest)
    return expected


def text_sha(text):
    return sha256(text.encode()).hexdigest()


def summaries(stage, ids, rooms):
    texts, hashes = {}, {}
    for limit in (32, 128):
        folder = stage / 'sender' / str(limit)
        file = folder / 'summaries.jsonl'
        marker = read_json(folder / 'complete.json')
        digest = marker['summaries_sha256']
        check(folder / 'config.json', marker['config_sha256'])
        check(file, digest)
        meta = read_json(folder / 'config.json')
        gen = meta['generation']
        require(meta['model_revision'] == REVISION and meta['dtype'] == 'bfloat16'
                and meta['template_sha256'] == TEMPLATE_SHA and meta['rooms_sha256'] == ROOMS_SHA
                and gen['max_new_tokens'] == limit and gen['do_sample'] is False and gen['num_beams'] == 1
                and gen['repetition_penalty'] == 1.05 and gen['eos_token_id'] == [151645, 151643],
                f'Unexpected sender configuration: {folder}')
        arm = f'summary{limit}'
        hashes[arm] = digest
        texts[arm] = {}
        for r in lines(file, ids):
            key = r['id']
            tokens = r['token_ids']
            require(r['limit'] == limit and r['text_sha256'] == text_sha(r['text'])
                    and r['log_sha256'] == text_sha(rooms[key]['log'])
                    and 0 < len(tokens) == r['generated_tokens'] <= limit
                    and (r['stop_reason'] == 'eos' if tokens[-1] in gen['eos_token_id'] else
                         r['stop_reason'] == 'length' and len(tokens) == limit), f'Invalid {arm}/{key}')
            texts[arm][key] = r['text']
    return texts, hashes


def message(arm, key, rooms, mapping, texts):
    source = mapping[key] if arm == 'inventory_mismatched' else key
    body = texts[arm][key] if arm.startswith('summary') else rooms[source][arm.split('_')[0]]
    return source, body, WRAPPER.format(message=body)


def provenance(stage, name, ids, baseline, mapping, hashes, url):
    code = set(baseline['code']) | {'eval/room_inspection.py', 'eval/run_room_inspection_local.py',
            'eval/run_information_asymmetry_local.py', 'eval/compare_container_hints.py', 'uv.lock'}
    code.update(str(p.relative_to(CODE_ROOT)) for p in (CODE_ROOT / 'eval').glob('inspection_timing*.py'))
    code.update(str(p.relative_to(CODE_ROOT)) for p in (CODE_ROOT / 'eval/inspection_probe').glob('*.py'))
    installed = {k: version(k) for k in baseline['versions']}
    require(installed == baseline['versions'], 'Dependency drift since Experiment A')
    return {**baseline, 'stage': stage.name, 'scope': stage.name + ' valid_seen', 'ids': ids,
            'receiver': name, 'inference': {**baseline['inference'], 'url': url},
            'image': IMAGE, 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'code': {p: sha256_file(CODE_ROOT / p) for p in sorted(code)}, 'weights_sha256': hashes,
            'mapping': mapping, 'mapping_sha256': MAPPING_SHA, 'mismatch_seed': 42,
            'rooms_sha256': ROOMS_SHA, 'template_sha256': TEMPLATE_SHA, 'wrapper': WRAPPER}


def validate_episode(record, row, arm, source, body, plan):
    key = row['id']
    expected = initial_history(row, step0=True)
    expected[-1]['content'] += '\n\n' + plan
    require(record['id'] == key and record['source_id'] == source and record['communication'] == arm
            and record['message_sha256'] == text_sha(body) and record['initial_messages'] == expected,
            f'{arm}/{key}: wrong injection')
    n = record['n_steps']
    reason = record['reason']
    turns = record['turns']
    require(reason in ('won', 'max_steps', 'done_not_won', 'max_tokens', 'parse_error')
            and record['success'] == (reason == 'won') and 0 < len(turns) <= 20
            and len(turns) == n + (reason in ('parse_error', 'max_tokens'))
            and (reason != 'max_steps' or n == 20)
            and all(len(record[k]) == n for k in ('actions', 'outputs', 'observations', 'admissible')),
            f'{arm}/{key}: invalid termination')
    timing = record['timing']
    require(turns[0]['timing']['cached_tokens'] == 0
            and timing['first_input_tokens'] == len(turns[0]['input_ids'])
            and timing['input_tokens'] == sum(len(t['input_ids']) for t in turns)
            and timing['generated_tokens'] == sum(len(t['token_ids']) for t in turns)
            and (timing['first_ttft_ms'] is None or 0 < timing['first_ttft_ms'] < math.inf)
            and all(math.isfinite(timing[k]) and timing[k] > 0 for k in
                    ('first_prefill_ms', 'model_ms', 'env_ms', 'episode_ms')),
            f'{arm}/{key}: invalid timing')


def run_arm(out, config, rows, rooms, texts, run=None):
    """Validate all prior receipts before resuming; run=None only checks completion."""
    arm = config['communication']
    manifest = out / 'config.json'
    done = out / 'complete.json'
    if manifest.exists():
        require(read_json(manifest) == config, f'Resume config mismatch: {out}')
    elif run is None:
        return False
    else:
        out.mkdir(parents=True, exist_ok=True)
        require(not any(p.name != 'config.tmp' for p in out.iterdir()), f'Missing manifest: {out}')
        save_json(manifest, config)
    marker = read_json(done) if done.exists() else None
    if marker is None and run is None:
        return False
    records, digests = [], {}
    for row in rows:
        key = row['id']
        source, body, plan = message(arm, key, rooms, config['mapping'], texts)
        path = out / key / 'episode.json'
        receipt = path.with_suffix('.sha256.json')
        if receipt.exists():
            digest = read_json(receipt)['sha256']
            check(path, digest)
            rec = read_json(path)
            validate_episode(rec, row, arm, source, body, plan)
        else:
            require(marker is None, f'Missing episode receipt: {path}')
            try:
                rec = run(row, plan)
                if rec['reason'] == 'execution_error':
                    raise RuntimeError(f"{key}: {rec.get('error')}")
                rec.update(source_id=source, communication=arm, message_sha256=text_sha(body),
                           seconds=rec['timing']['episode_ms'] / 1000)
                validate_episode(rec, row, arm, source, body, plan)
            except Exception as exc:
                save_json(out / key / 'execution_error.json', {'id': key, 'error': repr(exc)})
                raise
            digest = save_json(path, rec)
            save_json(receipt, {'sha256': digest})
            print(f"{out.parent.name}/{arm}/{key}: {rec['reason']} {rec['seconds']:.2f}s", flush=True)
        records.append(rec)
        digests[key] = digest
    require({p.parent.name for p in out.glob('seen_*/episode.json')} == set(digests), 'Unexpected episode')
    summary = {**summarize(records, rows), 'scope': config['scope'], 'communication': arm,
               'elapsed_s': sum(r['seconds'] for r in records)}
    report = out / 'summary.json'
    if marker is None:
        for file, sha in config['code'].items():
            check(CODE_ROOT / file, sha)
        save_json(report, summary)
    expected = {'episodes': len(rows), 'summary_sha256': sha256_file(report),
                'config_sha256': sha256_file(manifest), 'episode_sha256': digests}
    if marker is None:
        save_json(done, expected)
    else:
        require(marker == expected and read_json(report) == summary, f'Invalid completion: {out}')
    return True
