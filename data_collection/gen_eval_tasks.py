"""Enumerate all valid_seen initial states, without teacher actions or unseen games."""
import argparse
import json
from pathlib import Path
from alfworld_utils import make_plain_tw_env, strip_intro_text, list_games
from configs.config import config_for_parser
from data_collection.receiver_prompt import PROMPT_VERSION, STEP0_NO_COMM, initial_messages
from utils.hashing import sha256_file, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    experiment = config_for_parser(ap)
    N_VALID_SEEN = experiment['evaluation']['num_tasks']
    step0 = experiment['data'].get('receiver_prompt_mode') == STEP0_NO_COMM
    ETO_DATA = experiment['data']['source']['eto_path']
    ALFWORLD_GAMES = experiment['data']['source']['alfworld_games']
    ap.add_argument('--out', default=experiment['data']['eval_tasks']['output_path'], help='new evaluation input file')
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists()
    with open(ETO_DATA) as stream:
        instruction = json.load(stream)[0]['conversations'][0]['value']
    games = [Path(ALFWORLD_GAMES)/p for p in list_games(ALFWORLD_GAMES, 'valid_seen')]
    assert len(games) == N_VALID_SEEN, len(games)
    rows = []
    for i, game in enumerate(games):
        env = make_plain_tw_env(str(game.resolve()))
        try:
            task = strip_intro_text(env.reset()['feedback'])
        finally:
            env.close()
        rows.append({'id': f'seen_{i:03d}', 'game_file': str(game.resolve()),
            'game_sha256': sha256_file(str(game)),
            'sender_task': task, 'split': 'valid_seen',
             'messages': initial_messages(instruction, task, no_comm=step0),
             **({'receiver_prompt_version': PROMPT_VERSION} if step0 else {})})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write_json(str(out.with_suffix('.manifest.json')), {'count': len(rows),
        'sha256': sha256_file(str(out)), 'source': sha256_file(ETO_DATA),
        'experiment': {'settings': experiment, 'arguments': vars(a)},
        'scope': 'All configured valid_seen initial states. No expert actions; valid_unseen untouched.'})


if __name__ == '__main__':
    main()
