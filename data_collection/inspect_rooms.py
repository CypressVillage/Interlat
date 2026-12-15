"""Collect task-blind observations on the fixed ALFWorld valid_seen cohort."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from alfworld_utils import make_plain_tw_env


BASELINE = Path('docs/runs/2026-12-05-step0-paired-no-comm/artifacts/per-question.csv')
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
NAME = r'[a-z]+ [0-9]+'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect(env):
    # Only the room description before the first period after this marker
    # is used for coverage. Never copy reset feedback into the log.
    state = env.reset()
    room = state.feedback.partition('Looking quickly around you, you see ')[2].partition('.')[0]
    places = sorted(cmd[6:] for cmd in state['admissible_commands']
                    if cmd.startswith('go to '))
    if not places or places != sorted(re.findall(NAME, room)):
        raise ValueError('Movement commands differ from the initial room list')
    lines = []
    visited = []
    max_visits = 2 * len(places)
    while places:
        # Several receptacles can share a location; go to is then invalid.
        moves = {cmd[6:] for cmd in state['admissible_commands'] if cmd.startswith('go to ')}
        place = next((p for p in places if p in moves), None)
        if not moves or len(visited) >= max_visits:
            raise ValueError(f'No route to remaining places: {places}')
        if place is None:
            # Only co-located places remain. Walk away before returning.
            place = min(moves)
        else:
            places.remove(place)
        visited.append(place)
        if not re.fullmatch(NAME, place):
            raise ValueError(place)
        state, _, done = env.step('go to ' + place)
        if done:
            raise ValueError('Unexpected termination')
        lines.append(state.feedback)
        if state.feedback.endswith(f'The {place} is closed.'):
            state, _, done = env.step('open ' + place)
            if done:
                raise ValueError('Unexpected termination')
            lines.append(state.feedback)
    return '\n'.join(lines), visited


def compact(log, places):
    # Accept only complete observation sentences, including empty locations.
    lines = iter(log.splitlines())
    inventory = []
    seen = {}
    for place in places:
        line = next(lines)
        arrival = r'You arrive at loc \d+\. '
        if re.fullmatch(arrival + rf'The {place} is closed\.', line):
            line = next(lines)
            prefix = rf'You open the {place}\. The {place} is open\. In it'
        else:
            prefix = arrival + rf'(?:On the {place}|The {place} is open\. In it)'
        match = re.fullmatch(prefix + r', you see (.+)\.', line)
        if not match:
            raise ValueError((place, line))
        if place in seen:
            if seen[place] != match[1]:
                raise ValueError(f'Inconsistent repeat visit: {place}')
            continue
        seen[place] = match[1]
        if match[1] != 'nothing':
            items = re.split(r', (?:and )?| and ', match[1])
            if not all(re.fullmatch('a ' + NAME, item) for item in items):
                raise ValueError(line)
            inventory.append(place + ': ' + ', '.join(item[2:] for item in items))
    if next(lines, None) is not None:
        raise ValueError('Unconsumed observations')
    return '\n'.join(inventory)


def collect(pair):
    key, game = pair
    env = make_plain_tw_env(str(game.resolve()))
    try:
        log, places = inspect(env)
        return dict(id=key, log=log, inventory=compact(log, places))
    except Exception as exc:
        raise RuntimeError(f'Inspection failed: {key}') from exc
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=Path, default=Path('data/json_2.1.1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    games = {digest(path.read_bytes()): path for path in
             (args.games / 'valid_seen').glob('*/*/game.tw-pddl')}
    with BASELINE.open() as f:
        cohort = [(r['id'], r['game_sha256']) for r in csv.DictReader(f)]
    if ([i for i, _ in cohort] != [f'seen_{i:03d}' for i in range(140)]
            or len({sha for _, sha in cohort}) != 140):
        raise ValueError('Invalid baseline cohort')
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(collect, [(key, games[sha]) for key, sha in cohort]))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct', revision=REVISION)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for record in records:
        row = {'id': record['id']}
        for kind in ('log', 'inventory'):
            text = record[kind]
            data = text.encode()
            row[kind + '_tokens'] = len(tok.encode(text, add_special_tokens=False))
            row[kind + '_bytes'] = len(data)
            row[kind + '_gzip'] = len(gzip.compress(data, compresslevel=9, mtime=0))
            row[kind + '_sha256'] = digest(data)
        rows.append(row)
    (out / 'rooms.jsonl').write_bytes(b''.join((json.dumps(r) + '\n').encode() for r in records))
    with (out / 'lengths.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for field in rows[0]:
        if field.endswith(('_tokens', '_bytes', '_gzip')):
            values = sorted(r[field] for r in rows)
            stats[field] = dict(mean=round(statistics.mean(values), 2),
                                median=statistics.median(values), p90=values[125])
    (out / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    with (out / 'SHA256SUMS').open('w') as f:
        for name in ('rooms.jsonl', 'lengths.csv', 'summary.json'):
            print(digest((out / name).read_bytes()), name, sep='  ', file=f)
    print(stats)


if __name__ == '__main__':
    main()
