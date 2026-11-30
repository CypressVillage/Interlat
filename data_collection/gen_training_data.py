"""Prepare the configured successful ETO source with upstream conversation merging.

Step 0 groups successful trajectories by game_file before splitting them.
Historical configurations retain the original trajectory split. No evaluation tasks run.
"""
import argparse
import json
import random
from pathlib import Path
from configs.config import config_for_parser, load_config
from data_collection.receiver_prompt import PROMPT_VERSION, STEP0_NO_COMM, initial_messages, require_no_plan
from utils.hashing import sha256_file, write_json


def convert(row, games=None, *, no_comm=False):
    games = games if games is not None else load_config()['data']['source']['alfworld_games']
    turns = row['conversations']
    if len(turns) < 4:
        raise ValueError(f"{row['id']}: unexpected initial exchange")

    initial_roles = [turn['from'] for turn in turns[:3]]
    if initial_roles != ['human', 'gpt', 'human']:
        raise ValueError(f"{row['id']}: unexpected initial exchange")

    for i, turn in enumerate(turns):
        expected_role = 'human' if i % 2 == 0 else 'gpt'
        if turn['from'] != expected_role:
            raise ValueError(f"{row['id']}: nonalternating dialogue")

    messages = initial_messages(turns[0]['value'], turns[2]['value'], no_comm=no_comm)

    for turn in turns[3:]:
        role = 'assistant' if turn['from'] == 'gpt' else 'user'
        messages.append({
            'role': role,
            'content': turn['value']
        })
    if no_comm:
        require_no_plan(messages)

    games = Path(games).resolve()
    game = (Path(row['game_file']) / 'game.tw-pddl').resolve()
    if not game.is_relative_to(games):
        raise ValueError(f"{row['id']}: game resolves outside ALFWorld root: {games}")
    if not game.is_file():
        raise FileNotFoundError(f"{row['id']}: missing ALFWorld game: {game}")

    return {
        'id': row['id'],
        'game_file': str(game),
        'sender_task': turns[2]['value'],
        'messages': messages,
        **({'receiver_prompt_version': PROMPT_VERSION} if no_comm else {}),
    }


def split_by_game(rows, fraction, seed):
    games = sorted({r['game_file'] for r in rows})
    if len(games) < 2 or not 0 < fraction < 1:
        raise ValueError('game split requires at least two games and a fraction between zero and one')
    random.Random(seed).shuffle(games)
    n = max(1, int(len(games) * fraction))
    games_by_split = {'selection': sorted(games[:n]), 'fit': sorted(games[n:])}
    selection = set(games_by_split['selection'])
    splits = {'selection': [], 'fit': []}
    for row in rows:
        splits['selection' if row['game_file'] in selection else 'fit'].append(row)
    observed = {name: {r['game_file'] for r in rs} for name, rs in splits.items()}
    if (observed['fit'] & observed['selection']
            or any(observed[name] != set(paths) for name, paths in games_by_split.items())):
        raise ValueError('game_file split verification failed')
    return splits, games_by_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    experiment = config_for_parser(ap)
    data = experiment['data']['split']
    TRAIN_SOURCE = str(Path(experiment['data']['successful']['output_dir']) / 'alfworld_sft_successful.json')
    ALFWORLD_GAMES = experiment['data']['source']['alfworld_games']
    DATA_SPLIT_SEED = data['seed']
    ap.add_argument('--audit', default=str(Path(experiment['data']['replay']['output_dir']) / 'replay.jsonl'), help='complete replay audit')
    ap.add_argument('--out-dir', default=data['output_dir'], help='new prepared-data directory')
    arg = ap.parse_args()

    out = Path(arg.out_dir)
    with open(TRAIN_SOURCE) as stream:
        raw = json.load(stream)
    records = list(map(json.loads, Path(arg.audit).read_text().splitlines()))
    audit = {r['id']: r for r in records}
    if len(audit) != len(records):
        raise ValueError('duplicate audit trajectory IDs')
    ids = [r['id'] for r in raw]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('training source must contain nonempty, unique trajectory IDs')
    if not set(ids).issubset(audit):
        raise ValueError('training source contains IDs missing from replay audit')
    for trajectory_id in ids:
        record = audit[trajectory_id]
        if (record.get('success') is not True or record.get('reason') != 'won'
                or 'error' in record or 'close_error' in record):
            raise ValueError(f'{trajectory_id}: training source contains an unsuccessful trajectory')
    step0 = experiment['data'].get('receiver_prompt_mode') == STEP0_NO_COMM
    rows = [convert(r, ALFWORLD_GAMES, no_comm=step0) for r in raw]
    if step0:
        splits, games_by_split = split_by_game(rows, data['selection_fraction'], DATA_SPLIT_SEED)
    else:
        random.Random(DATA_SPLIT_SEED).shuffle(rows)
        n = max(1, int(len(rows) * data['selection_fraction']))
        splits = {'selection': rows[:n], 'fit': rows[n:]}
    out.mkdir(parents = True, exist_ok = False)

    split_metadata = {}
    if step0:
        games_root = Path(ALFWORLD_GAMES).resolve()
        split_manifest = out / 'game_file_split.json'
        split_hash = write_json(split_manifest, {name: [Path(p).relative_to(games_root).as_posix() for p in paths]
                                                for name, paths in games_by_split.items()})
        split_metadata = {'split_unit': 'game_file', 'game_overlap_count': 0,
                          'game_counts': {name: len(paths) for name, paths in games_by_split.items()},
                          'assistant_turn_counts': {name: sum(m['role'] == 'assistant' for r in rs for m in r['messages'])
                                                    for name, rs in splits.items()},
                          'game_file_split': {'path': split_manifest.name, 'sha256': split_hash}}
    hashes = {}
    for split,rs in splits.items():
        for r in rs:
            r['split'] = split
            r['current_environment_audit'] = audit[r['id']]
        path = out/f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii = False) + '\n' for r in rs))
        hashes[split] = sha256_file(str(path))
    write_json(
        str(out/'manifest.json'),
        {
            'games': str(Path(ALFWORLD_GAMES).resolve()),
            'source': str(Path(TRAIN_SOURCE).resolve()),
            'source_sha256': sha256_file(TRAIN_SOURCE),
            'audit_sha256':sha256_file(arg.audit),
            'counts':{ k:len(v) for k, v in splits.items() },
            'sha256':hashes,
            'shuffle_seed':DATA_SPLIT_SEED,
            'selection_fraction':data['selection_fraction'],
            'experiment': {'settings': experiment, 'arguments': vars(arg)},
            'rounding': 'floor, at least one selection game' if step0 else 'floor',
            'filtering':'successful replay only; no additional filtering during preparation',
            'action_rewriting':'none',
            'scope': ('Step 0 single-agent Receiver training' if step0 else
                      'user-authorized paper-alignment variant, not existing Step1 split'),
            **split_metadata,
            'limitations': [
                'Published ETO source is verified; exact final Interlat training artifact remains unverified.',
                ('5% selection fraction and seed 42 retained; this is a new game-level split.' if step0 else
                 'Selection ratio from paper; shuffle seed from upstream; exact paper split unavailable.'),
                'Uses current-environment successful replay records and preserves original supervision text.',
                'Task success does not imply all intermediate observations match.'
            ]
        })
    print({k:len(v) for k,v in splits.items()})


if __name__ == '__main__':main()
