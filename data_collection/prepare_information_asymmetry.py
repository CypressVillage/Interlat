"""Prepare sender-only container hints and generate the 20-game planning pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re


MODEL = 'Qwen/Qwen2.5-7B-Instruct'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
TEMPLATE_REF = 'cfb8745702ddf8b0de68d21ee9240aaa1a7bb311'
MAX_TOKENS = 512
SEED = 42
PILOT_COUNTS = {
    'look_at_obj_in_light': 4,
    'pick_and_place_simple': 3,
    'pick_clean_then_place_in_recep': 3,
    'pick_cool_then_place_in_recep': 3,
    'pick_heat_then_place_in_recep': 3,
    'pick_two_obj_and_place': 4,
}
HEADER = (
    'Planning advice for the episode (proposed future steps). '
    'Begin from the initial observation. Use environment feedback to confirm your location, '
    'inventory, and the outcome of each action.\n'
)
FOOTER = '\nEnd of planning advice.'


def prompt(task, actions, container):
    return (
        'You are the ALFWorld planning assistant. An actor will carry out the work in a text environment. '
        'Write a concise high-level plan for the entire goal using the initial observation below.\n\n'
        f'Initial observation and goal:\n{task}\n\n'
        f'Supported action templates (for reference):\n{actions}\n\n'
        f'Sender-only initial-state fact: the {container} holds at least one instance of the target object type.\n\n'
        'Return exactly four lines beginning with Step 1: through Step 4:. Use plain text. '
        'Cover the ordered subgoals all the way to completion. Use four single sentences only, with no '
        'blank lines, sub-bullets, or separate feedback lines; put any confirmation or fallback within '
        'the matching step. '
        'Use object types and constraints from the goal. Explicitly use the supplied container name and '
        'number to guide the search, but do not use other instance IDs or invent unobserved containers. '
        'Leave object instance IDs to the actor, and describe actions as future work, not as a fixed '
        'command script. Check that the target is visible before collecting it. If the goal requires '
        'cleaning, heating, or cooling, explicitly plan to perform that operation before final placement, '
        'never assume that the object starts in the required state. For a two-object goal, plan to find '
        'and place both items; the hint guarantees the location of only one. For a desklamp goal, '
        'plan to hold the target and use the lamp, not the target, and locate the lamp from feedback. '
        'The final step must complete the stated goal.'
    )


def eligible_containers(state, target_type):
    facts = state['_facts']
    by_predicate = {}
    for fact in facts:
        by_predicate.setdefault(fact.name, []).append(tuple(arg.name for arg in fact.arguments))
    pickupable = {args[0] for args in by_predicate['pickupable']}
    targets = {obj for obj, kind in by_predicate['objecttype']
               if kind == target_type and obj in pickupable}
    names = state['_entity_infos']
    return sorted({names[container].name for obj, container in by_predicate['inreceptacle']
                   if obj in targets and container in names})


def prepare(args):
    from alfworld_utils import make_plain_tw_env, strip_intro_text
    from utils.hashing import sha256_file

    rules = Path(__file__).with_name('alfworld_inst.txt')
    actions = '\n'.join(line for line in rules.read_text().splitlines() if re.match(r'^[1-9]\. ', line))
    if len(actions.splitlines()) != 9 or '6. use {obj}' not in actions:
        raise ValueError('Unexpected action templates')
    reference = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if len(reference) != 140 or len({row['game_sha256'] for row in reference}) != 140:
        raise ValueError('Expected 140 distinct baseline games')
    output = []
    for i, row in enumerate(reference):
        identity = row['id']
        if (identity != f'seen_{i:03d}' or row['split'] != 'valid_seen'
                or row['receiver_prompt_version'] != 'eto-actions-v2'
                or not row['messages'][-1]['content'].endswith(row['sender_task'])):
            raise ValueError(f'Unexpected baseline row: {identity}')
        suffix = Path(*Path(row['game_file']).parts[-4:])
        if suffix.parts[0] != 'valid_seen' or suffix.name != 'game.tw-pddl':
            raise ValueError(f'Not a valid_seen game: {suffix}')
        game = args.games / suffix
        if sha256_file(game) != row['game_sha256']:
            raise ValueError(f'Different game contents: {game}')
        family = suffix.parts[1].split('-')[0]
        if family not in PILOT_COUNTS:
            raise ValueError(f'Unexpected task family: {family}')
        # The goal describes the pickup target; ?ot in the lamp task is the light, not the target.
        goal = json.loads(game.read_text())['pddl_problem'].lower().split('(:goal', 1)[1]
        target_types = set(re.findall(r'\(objecttype\s+\?o[12]?\s+(\w+)\)', goal))
        if len(target_types) != 1:
            raise ValueError(f'Cannot identify the goal object type: {identity}')
        env = make_plain_tw_env(str(game.resolve()))
        try:
            state = env.reset()  # No step or expert lookup.
            if strip_intro_text(state['feedback']) != row['sender_task']:
                raise ValueError(f'Reset observation differs: {identity}')
            containers = eligible_containers(state, target_types.pop())
        finally:
            env.close()
        if not containers:
            raise ValueError(f'No target container in the reset state: {identity}')
        # One hint even for two-object goals. Hash selection avoids sorting preference and
        # uses neither a trajectory nor distance to the goal.
        hint = containers[int(row['game_sha256'], 16) % len(containers)]
        output.append({'id': identity, 'family': family, 'game_sha256': row['game_sha256'],
                       'container': hint, 'eligible_containers': containers,
                       'prompt': prompt(row['sender_task'], actions, hint)})

    rng = random.Random(SEED)
    selected = {item['id'] for family, count in PILOT_COUNTS.items()
                for item in rng.sample([row for row in output if row['family'] == family], count)}
    pilot = [row for row in output if row['id'] in selected]
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('sender_inputs.jsonl', output), ('pilot_inputs.jsonl', pilot)]:
        with (args.out / filename).open('x', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')
    save(args.out / 'input_manifest.json', {
        'reference_sha256': sha256_file(args.reference), 'rules_sha256': sha256_file(rules),
        'script_sha256': sha256_file(__file__), 'parent_template_commit': TEMPLATE_REF,
        'count': len(output), 'pilot_seed': SEED, 'pilot_counts': PILOT_COUNTS,
        'pilot_ids': [row['id'] for row in pilot],
        'hint_policy': 'One candidate container, sorted and indexed by game SHA-256 modulo count.',
    })
    print(f'Prepared {len(output)} sender inputs and {len(pilot)} pilot inputs', flush=True)


def save(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def audit(raw, hint, ended_eos):
    lines = raw.splitlines()
    return {
        'four_steps': len(lines) == 4 and all(
            re.match(rf'^Step {i}: \S', line) for i, line in enumerate(lines, 1)),
        'mentions_hint': bool(re.search(rf'\b{re.escape(hint)}\b', raw, re.I)),
        'has_protocol_markers': bool(re.search(
            r'(?im)^\s*(Thought|Action|Observation):|<bop>|<eop>|<\|im_(?:start|end)\|>', raw)),
        'ended_eos': ended_eos,
    }


def generate(args):
    import torch
    import transformers

    rows = [json.loads(line) for line in args.inputs.read_text().splitlines()]
    if args.full:
        if [row['id'] for row in rows] != [f'seen_{i:03d}' for i in range(140)]:
            raise ValueError('Full generation requires the ordered 140 valid_seen inputs')
    elif len(rows) != 20 or Counter(row['family'] for row in rows) != PILOT_COUNTS:
        raise ValueError('Generation in this pilot is limited to the stratified 20 inputs')
    kwargs = {'revision': REVISION, 'local_files_only': True}
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, **kwargs)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa', **kwargs).cuda()
    model.eval().requires_grad_(False)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    plans = []
    for row in rows:
        chat = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat, return_tensors='pt', add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_TOKENS,
                                    pad_token_id=tokenizer.eos_token_id)
        tokens = output[0, inputs.input_ids.shape[-1]:].tolist()
        raw = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        metrics = audit(raw, row['container'], bool(tokens and tokens[-1] in eos_ids))
        plans.append({'id': row['id'], 'family': row['family'], 'container': row['container'],
                      'raw': raw, 'text': HEADER + raw + FOOTER, 'token_ids': tokens, **metrics})
        print(f"{row['id']}: {len(tokens)} tokens, {metrics}", flush=True)
    save(args.output, {'model': MODEL, 'revision': REVISION, 'dtype': 'bfloat16', 'attention': 'sdpa',
                       'torch': torch.__version__, 'transformers': transformers.__version__,
                       'gpu': torch.cuda.get_device_name(), 'do_sample': False,
                       'max_new_tokens': MAX_TOKENS, 'plans': plans})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    prep = modes.add_parser('prepare')
    for flag in ('reference', 'games', 'out'):
        prep.add_argument(f'--{flag}', type=Path, required=True)
    gen = modes.add_parser('generate')
    for flag in ('inputs', 'output'):
        gen.add_argument(f'--{flag}', type=Path, required=True)
    gen.add_argument('--full', action='store_true', help='generate all 140 validated inputs')
    args = parser.parse_args()
    (prepare if args.mode == 'prepare' else generate)(args)


if __name__ == '__main__':
    main()
