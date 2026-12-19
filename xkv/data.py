import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(folder, split, count, reference):
    manifest = json.loads(Path(reference).read_text())
    if not 0 < count <= manifest['counts'][split]:
        raise ValueError(f'Invalid {split} count: {count}')
    files = [Path(folder).expanduser()/f'{split}{suffix}.jsonl' for suffix in ('', '.answers')]
    for path in files:
        if digest(path) != manifest['files'][path.name]:
            raise ValueError(f'Fingerprint mismatch: {path}')
    rows = []
    with files[0].open() as inputs, files[1].open() as answers:
        for _ in range(count):
            row, gold = json.loads(next(inputs)), json.loads(next(answers))
            if row['id'] != gold['id'] or any(len(row[s]) != 5 for s in ('sender', 'receiver')):
                raise ValueError('Invalid bridge split or answer order')
            rows.append((row, gold['answer']))
    return rows


def prompt(row, side):
    evidence = '\n\n'.join(title+'\n'+body for title, body in row[side])
    return evidence+'\n\nQuestion: '+row['question']
