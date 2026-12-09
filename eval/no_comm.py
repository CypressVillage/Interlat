"""Evaluate a frozen Receiver without a Sender or plan."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import signal
import time

from alfworld_utils import list_games, make_plain_tw_env, process_ob, strip_intro_text
from configs.config import CODE_ROOT, load_config
from data_collection.receiver_prompt import PROMPT_VERSION, STEP0_NO_COMM, initial_messages, require_no_plan
from eval.eval_text_communication import PLAN_INTRO, generate, summarize, task_type, validate_rows, validate_tokenizer
from eval.sglang_backend import SGLangError, SGLangReceiver
from eval.turns import PROTOCOL, action_turn
from utils.hashing import sha256_file, write_json


CONFIG_PATH = CODE_ROOT / 'configs' / 'qwen35_no_comm_eto_v2.yaml'
SOURCES = ('eval/no_comm.py', 'eval/eval_text_communication.py', 'eval/turns.py',
    'alfworld_utils.py', 'configs/config.py', 'utils/hashing.py')
LIGHT_GOAL_HINT = ('For a task that asks you to look at an object under a desklamp or examine it with a desklamp, '
    'first pick up the target object. While holding it, go to the desklamp and turn it on '
    'with `use {obj}` (where `{obj}` is the desklamp).')
NAVIGATION_HINT = ('Before opening a container or taking an object from it, use `go to {recep}` '
    'if you are not already at that container, and read the resulting observation. '
    'Open a container only if the observation says it is closed. '
    'Take an object only after you see it, using the exact object and container names from the observation, including their numbers.')
PLACEMENT_HINT = ('For a placement action, output `put {obj} in/on {recep}`. '
    'Write `in/on` exactly as shown, including the slash; do not replace it with just `in` or `on`.')
PLACEMENT_TASKS = {'pick_and_place_simple', 'pick_clean_then_place_in_recep',
    'pick_cool_then_place_in_recep', 'pick_heat_then_place_in_recep', 'pick_two_obj_and_place'}
CONTAINER_HINT = 'The {container} holds at least one instance of the target object type.'


def validate_step0_rows(config):
    path = Path(config['data']['eval_tasks']['output_path'])
    manifest = json.loads(path.with_suffix('.manifest.json').read_text())
    if manifest['experiment']['settings']['data'].get('receiver_prompt_mode') != STEP0_NO_COMM:
        raise ValueError('expected a Step 0 evaluation manifest')
    if sha256_file(path) != manifest['sha256']:
        raise ValueError('Step 0 evaluation input checksum mismatch')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if (len(rows) != manifest['count'] or len(rows) != config['evaluation']['num_tasks']
            or len({r['id'] for r in rows}) != len(rows)
            or len({Path(r['game_file']).resolve() for r in rows}) != len(rows)):
        raise ValueError('expected the complete unique valid_seen task set')
    games = Path(config['data']['source']['alfworld_games']).resolve()
    expected_games = {str((games / game).resolve()) for game in list_games(str(games), 'valid_seen')}
    if {str(Path(r['game_file']).resolve()) for r in rows} != expected_games:
        raise ValueError('Step 0 evaluation games differ from canonical valid_seen')
    source = Path(config['data']['source']['eto_path'])
    if sha256_file(source) != manifest['source']:
        raise ValueError('Step 0 ETO instruction source checksum mismatch')
    instruction = json.loads(source.read_text())[0]['conversations'][0]['value']
    for row in rows:
        game = Path(row['game_file']).resolve()
        if (row['split'] != 'valid_seen' or not game.is_relative_to(games / 'valid_seen')
                or row.get('receiver_prompt_version') != PROMPT_VERSION
                or sha256_file(game) != row['game_sha256']):
            raise ValueError('invalid Step 0 task provenance: ' + row['id'])
        expected = initial_messages(instruction, row['sender_task'], no_comm=True)
        if row['messages'] != expected:
            raise ValueError('expected a corrected, plan-free Step 0 task: ' + row['id'])
    return rows


def initial_history(row, light_goal_hint=False, navigation_hint=False, placement_hint=False, *, step0=False):
    history = [dict(message) for message in row['messages'][:2]]
    if [m['role'] for m in history] != ['system', 'user']:
        raise ValueError('expected initial system/user messages')
    if step0:
        if light_goal_hint or navigation_hint or placement_hint:
            raise ValueError('diagnostic prompt hints are not allowed for Step 0')
        require_no_plan(history)
        return history
    content = history[1]['content']
    suffix = '\n' + PLAN_INTRO
    if not content.endswith(suffix) or PLAN_INTRO in content[:-len(suffix)]:
        raise ValueError('expected exactly one empty trailing plan introduction')
    history[1]['content'] = content[:-len(suffix)]
    if light_goal_hint and Path(row['game_file']).parent.parent.name.split('-')[0] == 'look_at_obj_in_light':
        history[1]['content'] += '\n\n' + LIGHT_GOAL_HINT
    if navigation_hint:
        history[1]['content'] += '\n\n' + NAVIGATION_HINT
    if placement_hint and task_type(row) in PLACEMENT_TASKS:
        history[1]['content'] += '\n\n' + PLACEMENT_HINT
    return history


def placement_sample(rows, count, seed):
    candidates = [row for row in rows if task_type(row) in PLACEMENT_TASKS]
    if not 1 <= count <= len(candidates):
        raise ValueError(f'placement sample size must be between 1 and {len(candidates)}')
    return random.Random(seed).sample(candidates, count)


def rollout(generate_turn, row, config, plan=None):
    rec = {'id': row['id'], 'success': False, 'n_steps': 0, 'reason': None,
        'protocol': PROTOCOL, 'initial_messages': initial_history(row,
            light_goal_hint=config['evaluation'].get('light_goal_hint', False),
            navigation_hint=config['evaluation'].get('navigation_hint', False),
            placement_hint=config['evaluation'].get('placement_hint', False),
            step0=config['data'].get('receiver_prompt_mode') == STEP0_NO_COMM), 'turns': [],
        'actions': [], 'observations': [], 'admissible': [], 'outputs': []}
    if plan is not None:
        rec['initial_messages'][-1]['content'] += '\n\n' + plan
    history = list(rec['initial_messages'])
    env = None
    try:
        env = make_plain_tw_env(row['game_file'])
        state = env.reset()
        if ' '.join(strip_intro_text(state['feedback']).split()) != ' '.join(row['sender_task'].split()):
            raise ValueError('initial environment observation does not match prepared input')
        for _ in range(config['evaluation']['max_steps']):
            output = generate_turn(history)
            rec['turns'].append(output)
            try:
                parsed = action_turn(output['raw_output'], final=output['ended_eos'])
            except ValueError:
                parsed = None
            if parsed is None:
                rec['reason'] = 'max_tokens' if output['stop_reason'] == 'max_tokens' else 'parse_error'
                break
            text, action = parsed
            admissible = action in state.get('admissible_commands', [])
            state, _, done = env.step(action)
            observation = process_ob(state['feedback'])
            rec['n_steps'] += 1
            rec['actions'].append(action)
            rec['admissible'].append(admissible)
            rec['outputs'].append(text)
            rec['observations'].append(observation)
            if state['won']:
                rec.update(success=True, reason='won')
                break
            if done:
                rec['reason'] = 'done_not_won'
                break
            history.extend([{'role': 'assistant', 'content': text},
                {'role': 'user', 'content': 'Observation: ' + observation}])
        else:
            rec['reason'] = 'max_steps'
    except SGLangError:
        raise
    except Exception as error:
        rec.update(reason='execution_error', error=repr(error))
    finally:
        if env is not None:
            env.close()
    return rec


def load_model(config):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

    mc = config['model']
    name = mc['name_or_path']
    kwargs = {'local_files_only': True, 'revision': mc['revision']}
    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    validate_tokenizer(tok, AutoConfig.from_pretrained(name, **kwargs))
    model = AutoModelForImageTextToText.from_pretrained(name, **kwargs,
        dtype=getattr(torch, mc['dtype']), attn_implementation=mc['attention']).cuda().eval()
    return model.requires_grad_(False), tok


def step0_generator(checkpoint, engine, settings):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if (checkpoint / 'generation_config.json').is_file():
        generation = GenerationConfig.from_pretrained(checkpoint, local_files_only=True)
    else:
        model_config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        generation = GenerationConfig.from_model_config(model_config)
    eos = generation.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    eos = sorted({token for token in [*eos, tok.eos_token_id,
        tok.convert_tokens_to_ids('<|im_end|>')] if token is not None})
    return lambda history: engine.generate(tok, history, settings, eos,
        repetition_penalty=generation.repetition_penalty)


def save_json(path, value):
    # An interrupted episode must not leave a partial JSON file to be resumed.
    tmp = path.with_suffix('.tmp')
    digest = write_json(tmp, value)
    tmp.replace(path)
    return digest


def advice_mapping(ids, condition, seed):
    if condition == 'mismatched':
        shuffled = sorted(ids)
        random.Random(seed).shuffle(shuffled)
        return dict(zip(shuffled, shuffled[1:] + shuffled[:1]))
    return {key: key for key in ids}


def mapping_sha256(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def container_controls(input_file, rows, condition, seed):
    items = [json.loads(line) for line in input_file.read_text().splitlines()]
    by_id = {item['id']: item for item in items}
    ids = [row['id'] for row in rows]
    if len(items) != len(ids) or set(by_id) != set(ids):
        raise ValueError('Expected one archived container input for each valid_seen game')
    hints = {}
    for row in rows:
        item = by_id[row['id']]
        container = item['container']
        if (item['game_sha256'] != row['game_sha256'] or item['family'] != task_type(row)
                or not re.fullmatch(r'[a-z]+ [1-9][0-9]*', container)
                or container not in item['eligible_containers']):
            raise ValueError(f"Invalid archived container input: {row['id']}")
        hints[row['id']] = CONTAINER_HINT.format(container=container)
    return hints, advice_mapping(ids, condition, seed)


def planning_controls(plan_file, rows, condition, seed):
    from data_collection.prepare_information_asymmetry import FOOTER, HEADER, MODEL, REVISION, audit

    payload = json.loads(plan_file.read_text())
    items = payload['plans']
    ids = [row['id'] for row in rows]
    if (payload['model'] != MODEL or payload['revision'] != REVISION or payload['max_new_tokens'] != 512
            or payload['do_sample'] or {item['id'] for item in items} != set(ids) or len(items) != len(ids)):
        raise ValueError('Unexpected sender provenance or incomplete plan coverage')
    plans = {}
    for item in items:
        result = audit(item['raw'], item['container'], item['ended_eos'])
        # Ignoring a supplied hint is part of sender behavior, not a reason to drop a game.
        if (not all(result[k] for k in ('four_steps', 'ended_eos'))
                or result['has_protocol_markers'] or item['text'] != HEADER + item['raw'] + FOOTER):
            raise ValueError(f"Invalid sender plan: {item['id']}")
        plans[item['id']] = item['text']
    return plans, advice_mapping(ids, condition, seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH, help='diagnostic or Step 0 YAML')
    parser.add_argument('--receiver-checkpoint', type=Path, help='merged local Step 0 Receiver (required for inference)')
    parser.add_argument('--sglang-url', help='Step 0 SGLang server URL (default: http://127.0.0.1:31009)')
    advice = parser.add_mutually_exclusive_group()
    advice.add_argument('--sender-plans', type=Path, help='validated full Step 0 sender plans JSON')
    advice.add_argument('--container-inputs', type=Path, help='archived Step 0 sender inputs JSONL for one-sentence container hints')
    parser.add_argument('--plan-condition', choices=('matched', 'mismatched'))
    parser.add_argument('--mismatch-seed', type=int, default=42)
    parser.add_argument('--validate-only', action='store_true', help='validate Step 0 inputs without loading a model')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--limit', type=int, help='smoke only; requires a separate --out-dir')
    selection.add_argument('--sample-placement', type=int, help='random sample of placement tasks; requires --out-dir')
    parser.add_argument('--sample-seed', type=int, help='seed for --sample-placement (default: 42)')
    parser.add_argument('--out-dir', type=Path, help='override the dedicated output directory')
    parser.add_argument('--enable-thinking', action='store_true',
        help='enable the native thinking template for this run; requires --out-dir')
    parser.add_argument('--max-new-tokens', type=int,
        help='override the per-turn generation budget; requires --out-dir')
    parser.add_argument('--light-goal-hint', action='store_true',
        help='clarify the completion rule for look-at-object-in-light tasks; requires --out-dir')
    parser.add_argument('--navigation-hint', action='store_true',
        help='clarify navigation and exact-name requirements before open/take; requires --out-dir')
    parser.add_argument('--placement-hint', action='store_true',
        help='clarify the literal in/on placement syntax; requires --out-dir')
    args = parser.parse_args(argv)
    if args.limit is not None and (args.limit < 1 or args.out_dir is None):
        parser.error('--limit must be positive and requires --out-dir')
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    if args.sample_seed is not None and args.sample_placement is None:
        parser.error('--sample-seed requires --sample-placement')
    override = (args.enable_thinking or args.max_new_tokens is not None or args.light_goal_hint
        or args.navigation_hint or args.placement_hint or args.sample_placement is not None)
    if override and args.out_dir is None:
        parser.error('experimental overrides require a separate --out-dir')

    config = load_config(args.config)
    step0 = config['data'].get('receiver_prompt_mode') == STEP0_NO_COMM
    advice_file = args.sender_plans or args.container_inputs
    if bool(advice_file) != bool(args.plan_condition) or (advice_file is not None
            and (not step0 or args.out_dir is None or args.limit is not None or args.validate_only)):
        parser.error('advice controls require an advice file, --plan-condition, full Step 0 and --out-dir')
    if step0:
        if override:
            parser.error('Step 0 does not allow diagnostic prompt, decoding or sampling overrides')
        if args.validate_only:
            print(json.dumps({'validated': len(validate_step0_rows(config)), 'split': 'valid_seen'}))
            return
        if args.receiver_checkpoint is None or not (args.receiver_checkpoint / 'config.json').is_file():
            parser.error('Step 0 inference requires --receiver-checkpoint pointing to the merged local model')
        config['evaluation']['receiver_checkpoint_path'] = str(args.receiver_checkpoint.resolve())
    elif args.receiver_checkpoint is not None or args.validate_only or args.sglang_url is not None:
        parser.error('--receiver-checkpoint, --validate-only and --sglang-url are Step 0 options')
    if args.enable_thinking:
        config['model']['enable_thinking'] = True
    if args.max_new_tokens is not None:
        config['evaluation']['max_new_tokens'] = args.max_new_tokens
    if args.light_goal_hint:
        config['evaluation']['light_goal_hint'] = True
    if args.navigation_hint:
        config['evaluation']['navigation_hint'] = True
    if args.placement_hint:
        config['evaluation']['placement_hint'] = True
    rows = validate_step0_rows(config) if step0 else validate_rows(config)
    plans, plan_mapping = {}, {}
    communication = args.plan_condition or 'no_comm'
    if args.container_inputs is not None:
        plans, plan_mapping = container_controls(advice_file, rows, args.plan_condition, args.mismatch_seed)
        communication = 'container_' + communication
    elif args.sender_plans is not None:
        plans, plan_mapping = planning_controls(advice_file, rows, args.plan_condition, args.mismatch_seed)
    scope = 'full valid_seen'
    sampling = None
    if args.limit is not None:
        if args.limit >= len(rows):
            parser.error('--limit must be smaller than the full task count')
        rows = rows[:args.limit]
        scope = 'smoke'
    elif args.sample_placement is not None:
        seed = args.sample_seed if args.sample_seed is not None else 42
        sampling = {'method': 'uniform without replacement', 'seed': seed,
            'population': sum(task_type(row) in PLACEMENT_TASKS for row in rows),
            'size': args.sample_placement}
        try:
            rows = placement_sample(rows, args.sample_placement, seed)
        except ValueError as error:
            parser.error(str(error))
        scope = 'random placement sample from valid_seen'
    for row in rows:
        initial_history(row, light_goal_hint=args.light_goal_hint, navigation_hint=args.navigation_hint,
            placement_hint=args.placement_hint, step0=step0)
    default_out = Path(config['evaluation']['output_dir'])
    out = (args.out_dir or default_out).resolve()
    if args.limit is not None and out == default_out.resolve():
        parser.error('smoke output must be separate from the configured full-run directory')
    if override and out == default_out.resolve():
        parser.error('override output must be separate from the configured default directory')
    data_path = Path(config['data']['eval_tasks']['output_path'] if step0 else config['data']['input_path'])
    validation_path = data_path.with_suffix('.manifest.json') if step0 else config['data']['validation_path']
    sources = SOURCES + ('data_collection/receiver_prompt.py', 'data_collection/fix_eto_instructions.py',
        'eval/sglang_backend.py') if step0 else SOURCES
    if args.sender_plans is not None:
        sources += ('data_collection/prepare_information_asymmetry.py',)
    packages = ('torch', 'transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'alfworld', 'textworld')
    provenance = {'settings': config, 'ids': [row['id'] for row in rows],
        'scope': scope,
        'protocol': PROTOCOL, 'communication': communication,
        'config_sha256': sha256_file(args.config),
        'data_sha256': sha256_file(data_path),
        'validation_sha256': sha256_file(validation_path),
        'code': {p: sha256_file(CODE_ROOT / p) for p in sources},
        'versions': {p: importlib.metadata.version(p) for p in packages + (('requests',) if step0 else ())}}
    if advice_file is not None:
        key = 'container_hints' if args.container_inputs is not None else 'sender_plans'
        provenance[key] = {'sha256': sha256_file(advice_file),
            'mapping': plan_mapping, 'mapping_sha256': mapping_sha256(plan_mapping),
            'mismatch_seed': args.mismatch_seed if args.plan_condition == 'mismatched' else None}
        if args.container_inputs is not None:
            provenance[key]['template'] = CONTAINER_HINT
    if step0:
        checkpoint = Path(config['evaluation']['receiver_checkpoint_path'])
        engine = SGLangReceiver(args.sglang_url or 'http://127.0.0.1:31009', checkpoint,
            config['model']['receiver']['dtype'])
        provenance['inference'] = engine.provenance
        provenance['checkpoint_metadata'] = {p.name: sha256_file(p) for p in checkpoint.iterdir()
            if p.is_file() and p.suffix in ('.json', '.jinja', '.txt')}
    if sampling is not None:
        provenance['sampling'] = sampling
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != provenance:
            raise ValueError('resume provenance mismatch; use a new --out-dir')
    elif any(p.name != 'config.tmp' for p in out.iterdir()):
        raise ValueError('nonempty output directory without provenance')
    else:
        save_json(manifest, provenance)
    if (out / 'complete.json').exists():
        print((out / 'summary.json').read_text(), flush=True)
        return

    started = time.monotonic()
    records = []
    generate_turn = None

    def state(status, **extra):
        save_json(out / 'state.json', {'status': status, 'pid': os.getpid(),
            'completed': len(records), 'total': len(rows),
            'elapsed_s': time.monotonic() - started, **extra})

    def report():
        return {**summarize(records, rows), 'scope': provenance['scope'],
            'communication': communication, 'elapsed_s': sum(r['seconds'] for r in records)}

    def interrupted(signum, frame):
        raise KeyboardInterrupt('signal ' + str(signum))

    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        state('running')
        for row in rows:
            path = out / row['id'] / 'episode.json'
            if path.exists():
                records.append(json.loads(path.read_text()))
                continue
            if generate_turn is None:
                state('loading')
                if step0:
                    generate_turn = step0_generator(checkpoint, engine, config['evaluation'])
                else:
                    import torch

                    model, tok = load_model(config)
                    generate_turn = lambda history: generate(model, tok, history, config)
            state('running', task=row['id'])
            if not step0:
                torch.manual_seed(config['evaluation']['seed'])
            t0 = time.monotonic()
            source_id = plan_mapping.get(row['id'])
            record = rollout(generate_turn, row, config, plans.get(source_id))
            if source_id is not None:
                record['hint_source_id' if args.container_inputs is not None else 'plan_source_id'] = source_id
            record['seconds'] = time.monotonic() - t0
            save_json(path, record)
            records.append(record)
            save_json(out / 'summary.json', report())
            print(json.dumps({'id': row['id'], 'completed': len(records), 'total': len(rows),
                'success': record['success'], 'reason': record['reason'],
                'steps': record['n_steps'], 'seconds': record['seconds']}), flush=True)
        if any(sha256_file(CODE_ROOT / p) != digest for p, digest in provenance['code'].items()):
            raise ValueError('runtime source changed during evaluation')
        result = report()
        digest = save_json(out / 'summary.json', result)
        save_json(out / 'complete.json', {'episodes': len(records), 'summary_sha256': digest})
        state('completed')
        print(json.dumps(result), flush=True)
    except BaseException as error:
        state('interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=repr(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == '__main__':
    main()
