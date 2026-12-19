"""Export only question IDs and scores, without prompts, model answers or weights."""
import csv
import json
from pathlib import Path
from statistics import mean

from .data import load
from .evaluate import score


def main():
    root = Path.home()/'xkv-runs'
    cfg = json.loads(Path('xkv/configs/llama.json').read_text())
    dev = load(cfg['data'], 'dev', 100, cfg['reference'])
    seen = set(json.loads((root/'kvloom-public/dev-input.json').read_text())['seen'])
    modes = ('none','matched','zero','mismatch')
    table = []
    for name, path in [('independent','llama-qwen-70763-s0/dev-277'),
                       ('public-native','kvloom-e/native'),('public-project','kvloom-e/project'),
                       ('kvloom-ce','kvloom-d/dev-277'),('kvloom-margin','kvloom-f/dev-277')]:
        rows = [(r['id'],g) for r,g in dev if not name.startswith('public') or r['id'] not in seen]
        records = list(map(json.loads,(root/(path+'.jsonl')).read_text().splitlines()))
        conditions = modes
        if name.startswith('kvloom-'):
            conditions += ('swap_evidence',)
            records.extend(map(json.loads,(root/path).with_name('swap-277.jsonl').read_text().splitlines()))
        by_id = {(r['id'],r['mode']): r for r in records}
        assert len(by_id)==len(records)==len(rows)*len(conditions)
        for i,(rid,gold) in enumerate(rows):
            for mode in conditions:
                r = by_id[rid,mode]
                if mode in ('mismatch','swap_evidence'):
                    assert r['source']==rows[i-1][0]!=rid
                else:
                    assert r['source']==(None if mode=='none' else rid)
                assert score(r['prediction'],gold)==(r['em'],r['f1'])
                same = int(r['prediction']==by_id[rid,'matched']['prediction'])
                table.append([name,rid,mode,r['source'],r['f1'],r['em'],same,int(r['capped'])])
        for mode in conditions:
            a = [r for r in table if r[0]==name and r[2]==mode]
            print(name,mode,len(a),round(100*mean(r[4] for r in a),2),sum(r[5] for r in a),sum(r[6] for r in a))
    with Path('xkv/dev-scores.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['experiment','id','mode','source','f1','em','same_as_matched','capped'])
        w.writerows(table)


if __name__=='__main__':
    main()
