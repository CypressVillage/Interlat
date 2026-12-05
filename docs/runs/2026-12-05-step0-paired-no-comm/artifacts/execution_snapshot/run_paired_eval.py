"""Run the authorized, paired 140-game no-communication comparison."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

import requests
from transformers import AutoTokenizer, GenerationConfig

from configs.config import load_config
from eval.no_comm import validate_step0_rows
from eval.eval_text_communication import task_type
from utils.hashing import sha256_file, write_json

CODE = Path.cwd()
CONFIG = CODE / 'configs/step0_a100_20261203.yaml'
ROOT = CODE / 'data/runs/step0_a100_20261203/eval/paired_no_comm_20261205_a02'
ROOT.mkdir(parents=True, exist_ok=False)
BASE = Path('/home/zhaobocun/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28').resolve()
FINE = CODE / 'data/runs/step0_a100_20261203/receiver_train/full_seed0/receiver_step0_frozen'
IMAGE = '317b75ce527f'
PORT = '31019'
URL = f'http://127.0.0.1:{PORT}'
config = load_config(CONFIG)
rows = validate_step0_rows(config)
assert len(rows) == 140
tokenizers = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in (BASE, FINE)]
generations = [GenerationConfig.from_pretrained(p, local_files_only=True) for p in (BASE, FINE)]
for row in rows:
    ids = [t.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True) for t in tokenizers]
    assert ids[0] == ids[1], row['id']
for key in ('eos_token_id', 'pad_token_id', 'repetition_penalty'):
    assert getattr(generations[0], key) == getattr(generations[1], key), key
image = json.loads(subprocess.check_output(['docker', 'image', 'inspect', IMAGE], text=True))[0]
write_json(ROOT / 'protocol.json', dict(models={'base': str(BASE), 'finetuned': str(FINE)},
    config_sha256=sha256_file(CONFIG), input_sha256=sha256_file(config['data']['eval_tasks']['output_path']),
    initial_token_ids_equal=True, tasks=140, split='valid_seen', communication='none',
    max_steps=20, max_new_tokens=512, temperature=0, top_k=1, top_p=1,
    repetition_penalty=generations[0].repetition_penalty, image_id=image['Id'],
    image_digests=image.get('RepoDigests'), gpu=0, mem_fraction_static=0.45, max_total_tokens=32768,
    script_sha256=sha256_file(__file__)))
shutil.copy2(__file__, ROOT / 'run_paired_eval.py')
shutil.copy2(CONFIG, ROOT / CONFIG.name)
del tokenizers


def evaluate(label, checkpoint):
    name = f'zhaobocun-step0-{label}-20261205-a02'
    ready, ended = threading.Event(), threading.Event()
    command = ['docker', 'run', '--rm', '--name', name, '--gpus', 'device=0',
        '--network', 'host', '--shm-size', '2g',
        '--mount', 'type=bind,source=/home/share/latent/huggingface,target=/home/share/latent/huggingface,readonly',
        '--mount', f'type=bind,source={CODE},target={CODE},readonly',
        '-e', 'LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64',
        '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=4', IMAGE,
        'uv', 'run', '--no-project', '--offline', '--python', '/usr/bin/python', 'python', '-u',
        '-m', 'sglang.launch_server', '--model-path', str(checkpoint), '--tokenizer-path', str(checkpoint),
        '--host', '127.0.0.1', '--port', PORT, '--dtype', 'bfloat16', '--kv-cache-dtype', 'bfloat16',
        '--attention-backend', 'triton', '--sampling-backend', 'pytorch', '--mem-fraction-static', '0.45',
        '--max-total-tokens', '32768', '--random-seed', '0',
        '--context-length', '32768', '--max-running-requests', '1', '--disable-cuda-graph']
    write_json(ROOT / f'{label}_server_command.json', command)
    server = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def collect():
        with (ROOT / f'{label}_server.log').open('x') as log:
            for line in server.stdout:
                log.write(line)
                log.flush()
                if 'Application startup complete' in line or 'Uvicorn running on' in line:
                    ready.set()
        ended.set()
        ready.set()

    threading.Thread(target=collect, daemon=True).start()
    try:
        if not ready.wait(3600) or ended.is_set():
            raise RuntimeError(f'{label}: SGLang failed to start; inspect server log')
        response = requests.get(URL + '/server_info', timeout=60)
        response.raise_for_status()
        write_json(ROOT / f'{label}_server_info.json', response.json())
        print(label, 'server ready; starting 140 real episodes', flush=True)
        eval_command = ['uv', 'run', '--frozen', 'python', '-u', '-m', 'eval.no_comm',
            '--config', str(CONFIG), '--receiver-checkpoint', str(checkpoint),
            '--sglang-url', URL, '--out-dir', str(ROOT / label)]
        write_json(ROOT / f'{label}_eval_command.json', eval_command)
        with (ROOT / f'{label}_eval.log').open('x') as log:
            subprocess.run(eval_command, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert (ROOT / label / 'complete.json').is_file()
    finally:
        # Stop only the dedicated container created by this invocation.
        subprocess.run(['docker', 'stop', '--time', '20', name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=60)
        server.wait(timeout=60)


try:
    for label, checkpoint in (('base', BASE), ('finetuned', FINE)):
        write_json(ROOT / 'state.json', dict(status='running', stage=label))
        evaluate(label, checkpoint)
    paired, groups = [], {}
    for row in rows:
        records = [json.loads((ROOT / label / row['id'] / 'episode.json').read_text()) for label in ('base', 'finetuned')]
        assert all(r['id'] == row['id'] and r['initial_messages'] == row['messages'] for r in records)
        if any(r['reason'] == 'execution_error' for r in records):
            raise RuntimeError('Infrastructure/environment error: do not report a clean paired comparison')
        wins = [bool(r['success']) for r in records]
        kind = task_type(row)
        group = groups.setdefault(kind, dict(total=0, base_successes=0, finetuned_successes=0))
        group['total'] += 1
        group['base_successes'] += wins[0]
        group['finetuned_successes'] += wins[1]
        paired.append(dict(id=row['id'], task_type=kind, base_success=wins[0], finetuned_success=wins[1]))
    before = sum(r['base_success'] for r in paired)
    after = sum(r['finetuned_success'] for r in paired)
    result = dict(total=len(paired), base_successes=before, finetuned_successes=after,
        base_success_rate=before / len(paired), finetuned_success_rate=after / len(paired),
        difference_percentage_points=(after - before) / len(paired) * 100,
        failure_to_success=sum(not r['base_success'] and r['finetuned_success'] for r in paired),
        success_to_failure=sum(r['base_success'] and not r['finetuned_success'] for r in paired),
        by_task_type=groups, scope='single greedy paired run; valid_seen only')
    write_json(ROOT / 'paired_results.json', paired)
    write_json(ROOT / 'paired_summary.json', result)
    write_json(ROOT / 'state.json', dict(status='completed'))
    print(json.dumps(result, indent=2), flush=True)
except BaseException as error:
    write_json(ROOT / 'state.json', dict(status='failed', error=repr(error)))
    raise
