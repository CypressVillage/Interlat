"""Run isolated local SGLang receivers for the Step 0 planning comparison."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from configs.config import CODE_ROOT, load_config
from eval.no_comm import planning_controls, validate_step0_rows
from utils.hashing import write_json


CONFIG = CODE_ROOT / 'configs/step0_a100_20261203.yaml'
IMAGE = 'febfb971c735'


def wait_for_server(server, url):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and server.poll() is None:
        try:
            with urlopen(url + '/server_info', timeout=3) as response:
                return json.load(response)
        except (URLError, TimeoutError):
            time.sleep(2)
    raise RuntimeError('Dedicated SGLang server did not start; see server.log')


def evaluate(args, name, checkpoint, mount):
    root = args.out / name
    root.mkdir()
    url = f'http://127.0.0.1:{args.port}'
    container = f'alfworld-info-{name}-{args.port}'
    cidfile = root / 'container.id'
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
    command = ['docker', 'run', '--rm', '--name', container, '--gpus', 'all', '--network', 'host',
               '--cidfile', str(cidfile),
               '--shm-size', '2g', '--mount', f'type=bind,source={mount},target={mount},readonly',
               '-e', 'HF_HUB_OFFLINE=1', '-e', 'OMP_NUM_THREADS=4', args.image,
               'uv', 'run', '--no-project', '--offline', '--python', '/usr/bin/python3.12',
               'python', '-u', '-m', 'sglang.launch_server', '--model-path', str(checkpoint),
               '--tokenizer-path', str(checkpoint), '--host', '127.0.0.1', '--port', str(args.port),
               '--dtype', 'bfloat16', '--kv-cache-dtype', 'bfloat16', '--attention-backend', 'triton',
               '--sampling-backend', 'pytorch', '--context-length', '32768', '--max-total-tokens', '32768',
               '--mem-fraction-static', str(args.mem_fraction), '--random-seed', '0',
               '--max-running-requests', '1', '--disable-cuda-graph']
    write_json(root / 'server_command.json', command)
    with (root / 'server.log').open('x') as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            write_json(root / 'server_info.json', wait_for_server(server, url))
            conditions = ('no_comm',) if args.smoke else ('no_comm', 'matched', 'mismatched')
            for condition in conditions:
                out = root / condition
                cmd = [sys.executable, '-u', '-m', 'eval.no_comm', '--config', str(CONFIG),
                       '--receiver-checkpoint', str(checkpoint), '--sglang-url', url, '--out-dir', str(out)]
                if args.smoke:
                    cmd += ['--limit', str(args.smoke)]
                elif condition != 'no_comm':
                    cmd += ['--sender-plans', str(args.plans), '--plan-condition', condition]
                print(f'{name}/{condition}: started', flush=True)
                start = time.monotonic()
                with (root / f'{condition}.log').open('x') as eval_log:
                    subprocess.run(cmd, cwd=CODE_ROOT, stdout=eval_log, stderr=subprocess.STDOUT, check=True)
                if not (out / 'complete.json').is_file() or any(
                        json.loads(p.read_text())['reason'] == 'execution_error'
                        for p in out.glob('seen_*/episode.json')):
                    raise RuntimeError(f'{name}/{condition}: incomplete or environment execution error')
                print(f'{name}/{condition}: complete in {time.monotonic() - start:.1f}s', flush=True)
        finally:
            if cidfile.is_file():
                subprocess.run(['docker', 'stop', '--time', '10', cidfile.read_text().strip()], timeout=30,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            server.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', type=int, help='run this many no-communication episodes per receiver')
    mode.add_argument('--plans', type=Path, help='validated plans for full 140-game evaluation')
    parser.add_argument('--image', default=IMAGE)
    parser.add_argument('--port', type=int, default=31127)
    parser.add_argument('--mem-fraction', type=float, default=0.45)
    args = parser.parse_args()
    config = load_config(CONFIG)
    rows = validate_step0_rows(config)
    if args.plans:
        args.plans = args.plans.resolve()
        planning_controls(args.plans, rows, 'matched', 42)
    elif not 1 <= args.smoke < len(rows):
        parser.error('--smoke must be between 1 and 139')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    hub = Path.home() / '.cache/huggingface/hub'
    base = config['model']['receiver']
    base_path = hub / ('models--' + base['name_or_path'].replace('/', '--')) / 'snapshots' / base['revision']
    fine_path = Path(config['data']['paths']['run_dir']) / 'receiver_train/full_seed0/receiver_step0_frozen'
    for label, checkpoint, mount in [('base', base_path, hub), ('finetuned', fine_path, fine_path)]:
        evaluate(args, label, checkpoint, mount)


if __name__ == '__main__':
    main()
