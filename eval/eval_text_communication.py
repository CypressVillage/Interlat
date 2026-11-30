"""Text-only Sender -> Receiver diagnostic with native non-thinking chat templates.

No adapter, latent cache, expert actions, vocabulary changes, or cache rollback.
Each turn rebuilds the accepted history: Qwen3.5's recurrent cache cannot be
rolled back like an ordinary Transformer KV cache.
"""
import argparse
import copy
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import time

from alfworld_utils import make_plain_tw_env, process_ob, strip_intro_text
from configs.config import CODE_ROOT, load_config
from eval.turns import PROTOCOL, action_turn
from utils.hashing import sha256_file, write_json


PLAN_INTRO = 'Now, you are given a step-by-step plan to complete this task as follow: '


def validate_rows(config):
    path = Path(config['data']['input_path'])
    validation = json.loads(Path(config['data']['validation_path']).read_text())
    entry, = [s for s in validation['splits'] if s['split'] == 'valid_seen']
    if not validation['valid'] or sha256_file(path) != entry['derived_sha256']:
        raise ValueError('corrected ETO evaluation input checksum mismatch')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != config['evaluation']['num_tasks'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('expected the complete unique valid_seen task set')
    for row in rows:
        if row['split'] != 'valid_seen' or row.get('receiver_prompt_version') != 'eto-actions-v2':
            raise ValueError('only corrected eto-actions-v2 valid_seen inputs are allowed')
        if sha256_file(row['game_file']) != row['game_sha256']:
            raise ValueError('game checksum mismatch: '+row['id'])
        initial = row['messages'][:2]
        if [m['role'] for m in initial] != ['system', 'user']:
            raise ValueError('expected initial system/user messages')
        content = initial[1]['content']
        if not content.endswith(PLAN_INTRO) or 'task {obj} from {recep}' in content or 'toggle {obj} {recep}' in content:
            raise ValueError('unexpected plan introduction or uncorrected actions')
    return rows


def receiver_history(row, plan):
    # Deliberately exclude any later expert trajectory messages.
    history = copy.deepcopy(row['messages'][:2])
    if not history[1]['content'].endswith(PLAN_INTRO):
        raise ValueError('missing plan introduction')
    history[1]['content'] += plan
    return history


def task_type(row):
    return Path(row['game_file']).parent.parent.name.split('-')[0]


def validate_tokenizer(tok, model_config):
    # Transformers can construct an almost-empty fallback tokenizer when a
    # partially downloaded snapshot lacks its vocabulary. Reject that silently
    # loadable but invalid state before doing any model inference.
    text = model_config.text_config
    if (tok.convert_tokens_to_ids('<|endoftext|>') != text.eos_token_id
            or tok.eos_token_id != tok.convert_tokens_to_ids('<|im_end|>')
            or len(tok) < text.vocab_size - 1024):
        raise ValueError('tokenizer vocabulary/special tokens do not match Qwen3.5 weights')
    probe = 'Thought: search the desk.\nAction: go to desk 1\n'
    if tok.decode(tok.encode(probe, add_special_tokens=False)) != probe:
        raise ValueError('tokenizer text round-trip failed')


def summarize(records, rows):
    n = len(records)
    wins = sum(r['success'] for r in records)
    failures = Counter(r['reason'] for r in records)
    types = {r['id']: task_type(r) for r in rows}
    by_type = {}
    for kind in sorted(set(types.values())):
        subset = [r for r in records if types[r['id']] == kind]
        if subset:
            by_type[kind] = {'episodes': len(subset), 'successes': sum(r['success'] for r in subset),
                'success_rate': sum(r['success'] for r in subset)/len(subset)}
    return {'episodes': n, 'successes': wins, 'success_rate': wins/n if n else None,
        'reasons': dict(failures), 'errors': failures['execution_error'],
        'mean_steps': sum(r['n_steps'] for r in records)/n if n else None,
        'executed_actions': sum(r['n_steps'] for r in records),
        'admissible_actions': sum(sum(r['admissible']) for r in records), 'by_task_type': by_type,
        'scope': 'One text-communication run on corrected valid_seen; no valid_unseen; not a communication-effect comparison.'}


def generate(model, tok, history, config, sender=False):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    template_options = {key: config['model'][key] for key in ('enable_thinking',) if key in config['model']}
    ids = tok.apply_chat_template(history, tokenize=True, return_dict=False, add_generation_prompt=True,
        **template_options)
    prompt_length = len(ids)

    class ActionLineStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = tok.decode(input_ids[0, prompt_length:], skip_special_tokens=True)
            try:
                return action_turn(text) is not None
            except ValueError:
                return True

    settings = config['sender'] if sender else config['evaluation']
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    eos = sorted({token for token in [*eos, tok.eos_token_id,
        tok.convert_tokens_to_ids('<|im_end|>')] if token is not None})
    options = {'do_sample': sender, 'max_new_tokens': settings['max_new_tokens'],
        'pad_token_id': tok.pad_token_id, 'eos_token_id': eos, 'use_cache': True}
    if sender:
        options.update({k: settings[k] for k in ('temperature', 'top_p', 'top_k')})
    else:
        options['stopping_criteria'] = StoppingCriteriaList([ActionLineStop()])
    tensor = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        result = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), **options)
    tokens = result[0, prompt_length:].tolist()
    ended = bool(tokens and tokens[-1] in eos)
    raw = tok.decode(tokens, skip_special_tokens=True)
    return {'raw_output': raw, 'token_ids': tokens, 'input_ids': ids,
        'ended_eos': ended, 'generated_tokens': len(tokens),
        'stop_reason': 'eos' if ended else ('max_tokens' if len(tokens) == settings['max_new_tokens'] else 'action_line')}


def rollout(model, tok, row, plan, config, directory):
    rec = {'id': row['id'], 'success': False, 'n_steps': 0, 'reason': None,
        'actions': [], 'observations': [], 'admissible': [], 'outputs': [],
        'raw_outputs': [], 'stop_reasons': [], 'generated_tokens': [], 'protocol': PROTOCOL}
    env = None
    try:
        env = make_plain_tw_env(row['game_file'])
        state = env.reset()
        if ' '.join(strip_intro_text(state['feedback']).split()) != ' '.join(row['sender_task'].split()):
            raise ValueError('initial environment observation does not match prepared input')
        history = receiver_history(row, plan)
        write_json(str(directory/'initial_messages.json'), history)
        for step in range(config['evaluation']['max_steps']):
            output = generate(model, tok, history, config)
            write_json(str(directory/f'turn_{step+1:02d}.json'), output)
            raw = output['raw_output']
            rec['raw_outputs'].append(raw)
            rec['stop_reasons'].append(output['stop_reason'])
            rec['generated_tokens'].append(output['generated_tokens'])
            try:
                parsed = action_turn(raw, final=output['ended_eos'])
            except ValueError:
                parsed = None
            if parsed is None:
                rec['reason'] = 'max_tokens' if output['stop_reason'] == 'max_tokens' else 'parse_error'
                break
            text, action = parsed
            rec['outputs'].append(text)
            rec['actions'].append(action)
            rec['admissible'].append(action in state.get('admissible_commands', []))
            state, _, done = env.step(action)
            rec['n_steps'] += 1
            observation = process_ob(state['feedback'])
            rec['observations'].append(observation)
            if state['won']:
                rec['success'] = True
                rec['reason'] = 'won'
                break
            if done:
                rec['reason'] = 'done_not_won'
                break
            history.extend([{'role': 'assistant', 'content': text},
                {'role': 'user', 'content': 'Observation: '+observation}])
        else:
            rec['reason'] = 'max_steps'
    except Exception as error:
        rec.update({'reason': 'execution_error', 'error': repr(error)})
    finally:
        if env is not None:
            env.close()
    return rec


def main():
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, AutoModelForImageTextToText

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/qwen35_text_eto_v2_20261119.yaml')
    parser.add_argument('--limit', type=int, default=0, help='smoke only; use a separate output directory')
    parser.add_argument('--out-dir', help='override output directory')
    args = parser.parse_args()
    config = load_config(args.config)
    rows = validate_rows(config)
    if args.limit:
        if args.limit < 1:
            raise ValueError('limit must be positive')
        rows = rows[:args.limit]
    out = Path(args.out_dir or config['evaluation']['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    sources = ['eval/eval_text_communication.py', 'eval/turns.py', 'alfworld_utils.py',
        'configs/config.py', 'utils/hashing.py']
    provenance = {'settings': config, 'arguments': vars(args), 'ids': [r['id'] for r in rows],
        'data_sha256': sha256_file(config['data']['input_path']),
        'validation_sha256': sha256_file(config['data']['validation_path']),
        'config_sha256': sha256_file(args.config),
        'code': {p: sha256_file(CODE_ROOT/p) for p in sources},
        'versions': {p: importlib.metadata.version(p) for p in ('torch', 'transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'alfworld', 'textworld')},
        'protocol': PROTOCOL, 'communication': 'Decoded Sender text appended to initial user plan introduction; no latent/delimiters/adapter',
        'history': 'Native chat template per turn; only accepted assistant text and real observations; fresh cache each turn',
        'sender_prompt': '\n    Please provide a general plan to solve this task.\n\n\n    The task is: {sender_task}\n    ',
        'scope': 'smoke' if args.limit else 'full valid_seen'}
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text()) != provenance:
            raise ValueError('resume provenance mismatch; use a new directory')
    elif any(out.iterdir()):
        raise ValueError('nonempty output directory without provenance')
    else:
        write_json(str(out/'config.json'), provenance)
        for p in sources:
            target = out/'source'/p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((CODE_ROOT/p).read_bytes())
    started = time.time()
    def state(status, **extra):
        write_json(str(out/'state.json'), {'status': status, 'pid': os.getpid(), 'elapsed_s': time.time()-started, **extra})
    def interrupted(signum, frame):
        raise KeyboardInterrupt('signal '+str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    records = []
    state('loading', total=len(rows))
    try:
        mc = config['model']
        tok = AutoTokenizer.from_pretrained(mc['name_or_path'], revision=mc['revision'], local_files_only=True)
        model_config = AutoConfig.from_pretrained(mc['name_or_path'], revision=mc['revision'], local_files_only=True)
        validate_tokenizer(tok, model_config)
        model = AutoModelForImageTextToText.from_pretrained(mc['name_or_path'], revision=mc['revision'],
            dtype=getattr(torch, mc['dtype']), attn_implementation=mc['attention'], local_files_only=True).cuda().eval()
        model.requires_grad_(False)
        for row in rows:
            directory = out/row['id']
            directory.mkdir(exist_ok=True)
            episode_path = directory/'episode.json'
            if episode_path.exists():
                records.append(json.loads(episode_path.read_text()))
                continue
            state('running', task=row['id'], completed=len(records), total=len(rows))
            t0 = time.time()
            sender_path = directory/'sender.json'
            if sender_path.exists():
                sender = json.loads(sender_path.read_text())
            else:
                seed = int(hashlib.sha256((str(config['sender']['seed'])+':'+row['id']).encode()).hexdigest()[:15], 16)
                random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                prompt = provenance['sender_prompt'].format(sender_task=row['sender_task'])
                sender = generate(model, tok, [{'role': 'user', 'content': prompt}], config, sender=True)
                sender['seed'] = seed
                write_json(str(sender_path), sender)
            torch.manual_seed(config['evaluation']['seed'])
            record = rollout(model, tok, row, sender['raw_output'], config, directory)
            record.update({'seconds': time.time()-t0, 'sender_capped': not sender['ended_eos']})
            write_json(str(episode_path), record)
            records.append(record)
            write_json(str(out/'summary.json'), summarize(records, rows))
            print(json.dumps({'id': row['id'], 'completed': len(records), 'total': len(rows),
                'successes': sum(r['success'] for r in records), 'reason': record['reason'],
                'steps': record['n_steps'], 'seconds': record['seconds']}), flush=True)
        if any(sha256_file(CODE_ROOT/p) != digest for p, digest in provenance['code'].items()):
            raise ValueError('runtime source changed during evaluation')
        report = summarize(records, rows)
        report.update({'elapsed_s': time.time()-started, 'sender_capped': sum(r['sender_capped'] for r in records)})
        write_json(str(out/'summary.json'), report)
        write_json(str(out/'complete.json'), {'episodes': len(records), 'summary_sha256': sha256_file(out/'summary.json'),
            'artifacts_sha256': {str(p.relative_to(out)): sha256_file(p) for p in out.rglob('*.json') if p.name not in ('state.json', 'complete.json')}})
        state('completed', completed=len(records), total=len(rows))
        print(json.dumps(report), flush=True)
    except BaseException as error:
        state('interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', completed=len(records), error=repr(error))
        raise


if __name__ == '__main__':
    main()
