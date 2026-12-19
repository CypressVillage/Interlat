"""Prepare a local Python 3.12 copy of the pinned Python 3.14 sources and dev IDs."""
import hashlib
import argparse
import json
from pathlib import Path
import subprocess


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', action='store_true')
    validation = parser.parse_args().validation
    repo = Path('vendor/kvloom-xkv')
    rev = '146ae229d3a1d5f0c2aa972aeb3096cb409b9b09'
    if subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip() != rev:
        raise ValueError('Wrong kvloom revision')
    subprocess.run(['git','-C',repo,'diff','--exit-code','HEAD','--','src'],check=True)
    for src in (repo/'src/kvloom').rglob('*.py'):
        dst = Path('vendor/kvloom-py312')/src.relative_to(repo/'src')
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_text('from __future__ import annotations\n'+src.read_text())
    home = Path.home()
    manifest = json.loads(Path('../repro/hotpot-bridge/fingerprints.json').read_text())
    split = 'validation' if validation else 'dev'
    dev = home/f'hotpot-bridge-devonly/{split}.jsonl'
    if hashlib.sha256(dev.read_bytes()).hexdigest() != manifest['files'][dev.name]:
        raise ValueError(f'Wrong {split} split')
    ids = {json.loads(line)['id'] for line in dev.read_text().splitlines()[:5899 if validation else 100]}
    raw, seen = {}, []
    for name, sha in sorted(manifest['source_sha256'].items()):
        if not name.startswith('validation-' if validation else 'train-'):
            continue
        path = home/'hotpot-raw'/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(name)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for r in batch.to_pylist():
                if r['id'] in ids:
                    raw[r['id']] = r
                if len(seen)<(80 if validation else 4000) and r['type']=='bridge' and len(set(r['supporting_facts']['title']))==2:
                    seen.append(r['id'])
    assert set(raw)==ids and len(seen)==(80 if validation else 4000)
    print('Possible upstream overlap:',split,len(ids.intersection(seen)))
    out = home/f'xkv-runs/kvloom-public/{split}-input.json'
    out.write_text(json.dumps(dict(raw=raw,seen=seen)))


if __name__ == '__main__':
    main()
