"""Evaluate the frozen Qwen3.5 Receiver without a Sender or plan."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time

from alfworld_utils import make_plain_tw_env, process_ob, strip_intro_text
from configs.config import CODE_ROOT, load_config
from eval.eval_text_communication import PLAN_INTRO, generate, summarize, validate_rows, validate_tokenizer
from eval.turns import PROTOCOL, action_turn
from utils.hashing import sha256_file, write_json


CONFIG_PATH = CODE_ROOT / 'configs' / 'qwen35_no_comm_eto_v2.yaml'
SOURCES = ('eval/no_comm.py', 'eval/eval_text_communication.py', 'eval/turns.py',
    'alfworld_utils.py', 'configs/config.py', 'utils/hashing.py')
LIGHT_GOAL_HINT = ('For a task that asks you to look at an object under a desklamp or examine it with a desklamp, '
    'first pick up the target object. While holding it, go to the desklamp and turn it on '
    'with `use {obj}` (where `{obj}` is the desklamp).')


def initial_history(row, light_goal_hint=False):
    history = [dict(message) for message in row['messages'][:2]]
    if [m['role'] for m in history] != ['system', 'user']:
        raise ValueError('expected initial system/user messages')
    content = history[1]['content']
    suffix = '\n' + PLAN_INTRO
    if not content.endswith(suffix) or PLAN_INTRO in content[:-len(suffix)]:
        raise ValueError('expected exactly one empty trailing plan introduction')
    history[1]['content'] = content[:-len(suffix)]
    if light_goal_hint and Path(row['game_file']).parent.parent.name.split('-')[0] == 'look_at_obj_in_light':
        history[1]['content'] += '\n\n' + LIGHT_GOAL_HINT
    return history


def rollout(model, tok, row, config):
    rec = {'id': row['id'], 'success': False, 'n_steps': 0, 'reason': None,
        'protocol': PROTOCOL, 'initial_messages': initial_history(row,
            light_goal_hint=config['evaluation'].get('light_goal_hint', False)), 'turns': [],
        'actions': [], 'observations': [], 'admissible': [], 'outputs': []}
    history = list(rec['initial_messages'])
    env = None
    try:
        env = make_plain_tw_env(row['game_file'])
        state = env.reset()
        if ' '.join(strip_intro_text(state['feedback']).split()) != ' '.join(row['sender_task'].split()):
            raise ValueError('initial environment observation does not match prepared input')
        for _ in range(config['evaluation']['max_steps']):
            output = generate(model, tok, history, config)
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
    kwargs = {'revision': mc['revision'], 'local_files_only': True}
    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    validate_tokenizer(tok, AutoConfig.from_pretrained(name, **kwargs))
    model = AutoModelForImageTextToText.from_pretrained(name, **kwargs,
        dtype=getattr(torch, mc['dtype']), attn_implementation=mc['attention']).cuda().eval()
    return model.requires_grad_(False), tok


def save_json(path, value):
    # An interrupted episode must not leave a partial JSON file to be resumed.
    tmp = path.with_suffix('.tmp')
    digest = write_json(tmp, value)
    tmp.replace(path)
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='smoke only; requires a separate --out-dir')
    parser.add_argument('--out-dir', type=Path, help='override the dedicated output directory')
    parser.add_argument('--enable-thinking', action='store_true',
        help='enable the native thinking template for this run; requires --out-dir')
    parser.add_argument('--max-new-tokens', type=int,
        help='override the per-turn generation budget; requires --out-dir')
    parser.add_argument('--light-goal-hint', action='store_true',
        help='clarify the completion rule for look-at-object-in-light tasks; requires --out-dir')
    args = parser.parse_args(argv)
    if args.limit is not None and (args.limit < 1 or args.out_dir is None):
        parser.error('--limit must be positive and requires --out-dir')
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    override = args.enable_thinking or args.max_new_tokens is not None or args.light_goal_hint
    if override and args.out_dir is None:
        parser.error('experimental overrides require a separate --out-dir')

    config = load_config(CONFIG_PATH)
    if args.enable_thinking:
        config['model']['enable_thinking'] = True
    if args.max_new_tokens is not None:
        config['evaluation']['max_new_tokens'] = args.max_new_tokens
    if args.light_goal_hint:
        config['evaluation']['light_goal_hint'] = True
    rows = validate_rows(config)
    if args.limit is not None:
        if args.limit >= len(rows):
            parser.error('--limit must be smaller than the full task count')
        rows = rows[:args.limit]
    for row in rows:
        initial_history(row, light_goal_hint=args.light_goal_hint)
    default_out = Path(config['evaluation']['output_dir'])
    out = (args.out_dir or default_out).resolve()
    if args.limit is not None and out == default_out.resolve():
        parser.error('smoke output must be separate from the configured full-run directory')
    if override and out == default_out.resolve():
        parser.error('override output must be separate from the configured default directory')
    provenance = {'settings': config, 'ids': [row['id'] for row in rows],
        'scope': 'smoke' if args.limit is not None else 'full valid_seen',
        'protocol': PROTOCOL, 'communication': 'no_comm',
        'config_sha256': sha256_file(CONFIG_PATH),
        'data_sha256': sha256_file(config['data']['input_path']),
        'validation_sha256': sha256_file(config['data']['validation_path']),
        'code': {p: sha256_file(CODE_ROOT / p) for p in SOURCES},
        'versions': {p: importlib.metadata.version(p) for p in (
            'torch', 'transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'alfworld', 'textworld')}}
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

    import torch

    started = time.monotonic()
    records = []
    model = tok = None

    def state(status, **extra):
        save_json(out / 'state.json', {'status': status, 'pid': os.getpid(),
            'completed': len(records), 'total': len(rows),
            'elapsed_s': time.monotonic() - started, **extra})

    def report():
        return {**summarize(records, rows), 'scope': provenance['scope'],
            'communication': 'no_comm', 'elapsed_s': sum(r['seconds'] for r in records)}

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
            if model is None:
                state('loading')
                model, tok = load_model(config)
            state('running', task=row['id'])
            torch.manual_seed(config['evaluation']['seed'])
            t0 = time.monotonic()
            record = rollout(model, tok, row, config)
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
