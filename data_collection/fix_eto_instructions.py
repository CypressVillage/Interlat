"""Run once to copy prepared ETO inputs with corrected Receiver instructions.

Training and evaluation do not import this module. They read the saved JSONL
files selected by their YAML. Existing sources and destinations are never edited.
"""
import argparse
import copy
import json
from pathlib import Path

from configs.config import DEFAULT_CONFIG, load_config
from utils.hashing import sha256_file


CORRECTIONS = (
    ('2. task {obj} from {recep}', '2. take {obj} from {recep}'),
    ('6. toggle {obj} {recep}', '6. use {obj}'),
)


def fix_instruction(text):
    lines = text.splitlines(keepends=True)
    for old, new in CORRECTIONS:
        indices = [i for i, line in enumerate(lines) if line.strip() in (old, new)]
        if len(indices) != 1:
            raise ValueError('expected exactly one instruction rule: '+old)
        i = indices[0]
        if lines[i].strip() == old:
            lines[i] = lines[i].replace(old, new, 1)
    return ''.join(lines)


def fix_records(rows):
    corrected = copy.deepcopy(rows)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate record IDs')
    for row in corrected:
        user = next((m for m in row['messages'] if m['role'] == 'user'), None)
        if user is None:
            raise ValueError('missing initial user message: '+row['id'])
        user['content'] = fix_instruction(user['content'])
        row['receiver_prompt_version'] = 'eto-actions-v2'
    return corrected


def write_new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)


def fix_inputs(source_config, target_config):
    source = load_config(source_config); target = load_config(target_config)
    src_train = Path(source['data']['split']['output_dir'])
    dst_train = Path(target['data']['split']['output_dir'])
    src_eval = Path(source['data']['eval_tasks']['output_path'])
    dst_eval = Path(target['data']['eval_tasks']['output_path'])
    pairs = [(src_train/(name+'.jsonl'), dst_train/(name+'.jsonl'))
             for name in ('fit', 'selection')] + [(src_eval, dst_eval)]
    manifests = [(src_train/'manifest.json', dst_train/'manifest.json'),
                 (src_eval.with_suffix('.manifest.json'), dst_eval.with_suffix('.manifest.json'))]
    destinations = [p for _, p in pairs+manifests]
    if len({p.resolve() for p in destinations}) != len(destinations):
        raise ValueError('output paths collide')
    sources = {p.resolve() for p, _ in pairs+manifests}
    for path in destinations:
        if path.exists() or path.resolve() in sources:
            raise FileExistsError('refusing existing/source path: '+str(path))

    # Validate and transform everything before creating any output file.
    original_manifests = [json.loads(p.read_text()) for p, _ in manifests]
    datasets = []
    for i, (src, _) in enumerate(pairs):
        expected = (original_manifests[0]['sha256'][('fit', 'selection')[i]] if i < 2
                    else original_manifests[1]['sha256'])
        if sha256_file(src) != expected:
            raise ValueError('source manifest checksum mismatch: '+str(src))
        rows = [json.loads(line) for line in src.read_text().splitlines()]
        datasets.append(fix_records(rows))

    output_hashes = {}
    for (_, dst), rows in zip(pairs, datasets):
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        output_hashes[str(dst)] = sha256_file(dst)
    derivation = {'operation': 'One-time Receiver instruction correction; no trajectory/action rewriting',
        'script_sha256': sha256_file(__file__),
        'source_config_sha256': sha256_file(source_config),
        'target_config_sha256': sha256_file(target_config),
        'corrections': [dict(original=a, corrected=b) for a, b in CORRECTIONS],
        'source_files': {str(p): sha256_file(p) for p, _ in pairs+manifests}}
    for i, ((_, destination), previous) in enumerate(zip(manifests, original_manifests)):
        manifest = copy.deepcopy(previous)
        manifest['derivation'] = derivation
        manifest['sha256'] = ({name: output_hashes[str(dst_train/(name+'.jsonl'))]
                               for name in ('fit', 'selection')} if i == 0 else output_hashes[str(dst_eval)])
        write_new_json(destination, manifest)
    return {str(dst): len(rows) for (_, dst), rows in zip(pairs, datasets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-config', default=str(DEFAULT_CONFIG), help='YAML pointing to original prepared inputs')
    parser.add_argument('--config', required=True, help='new YAML pointing to corrected output directories')
    args = parser.parse_args()
    print(json.dumps(fix_inputs(args.source_config, args.config), ensure_ascii=False))


if __name__ == '__main__':
    main()
