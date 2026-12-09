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
from eval.no_comm import container_controls, mapping_sha256, planning_controls, validate_step0_rows
from eval.sglang_backend import SERVER_FIELDS
from utils.hashing import sha256_file, write_json


CONFIG = CODE_ROOT / 'configs/step0_a100_20261203.yaml'
IMAGE = 'febfb971c735'
ARCHIVE = CODE_ROOT / 'data/runs/information_asymmetry_local_20261207'
MAPPING_SHA = '142c0671ce2740ed8504b83fecbed09431c48e7001e4435148f7fa6d307bd778'
DATA_SHA = '43cfa3674661e3b7a87ee812ac583c9b5fcf1f3852a6de0cdbb6ba23fc67cfe0'
PLAN_SHA = 'daef4996e48005d2d5b006a84b3f5d987ff6d7d9d789ae3d333fcdae764e2f16'


def wait_for_server(server, url, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and server.poll() is None:
        try:
            with urlopen(url + '/server_info', timeout=3) as response:
                return json.load(response)
        except (URLError, TimeoutError):
            time.sleep(2)
    raise RuntimeError(f'Dedicated SGLang server not ready (startup limit {timeout}s, '
                       f'exit status {server.poll()}); see server.log')


def validate_completed_arm(out):
    marker = json.loads((out / 'complete.json').read_text())
    episodes = list(out.glob('seen_*/episode.json'))
    if (len(episodes) != 140 or marker['episodes'] != len(episodes)
            or marker['summary_sha256'] != sha256_file(out / 'summary.json')
            or any(json.loads(p.read_text())['reason'] == 'execution_error' for p in episodes)):
        raise RuntimeError(f'Incomplete or invalid archived episodes: {out}')


def evaluate(args, name, checkpoint, mount):
    root = args.out / name
    root.mkdir(exist_ok=bool(args.container_inputs))
    if args.container_inputs and all((root / c / 'complete.json').is_file()
                                     for c in ('matched', 'mismatched')):
        for condition in ('matched', 'mismatched'):
            validate_completed_arm(root / condition)
        print(f'{name}: both arms already complete; skipping server startup', flush=True)
        return
    url = f'http://127.0.0.1:{args.port}'
    container = f'alfworld-info-{name}-{args.port}'
    cidfile = root / 'container.id'
    if args.container_inputs and cidfile.exists():
        check = subprocess.run(['docker', 'container', 'inspect', cidfile.read_text().strip()],
                               capture_output=True, text=True)
        if check.returncode == 0 or 'no such container:' not in check.stderr.lower():
            raise RuntimeError(f'Cannot verify that the previous dedicated server is gone: {cidfile}')
        cidfile.unlink()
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
    log_mode = 'a' if args.container_inputs else 'x'
    with (root / 'server.log').open(log_mode) as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            info = wait_for_server(server, url, args.startup_timeout)
            write_json(root / 'server_info.json', info)
            conditions = ('no_comm',) if args.smoke else ('no_comm', 'matched', 'mismatched')
            if args.container_inputs:
                previous = json.loads((ARCHIVE / 'receiver_full' / name / 'matched/config.json').read_text())
                metadata = {p.name: sha256_file(p) for p in checkpoint.iterdir()
                            if p.is_file() and p.suffix in ('.json', '.jinja', '.txt')}
                if (any(info.get(k) != previous['inference'].get(k) for k in SERVER_FIELDS)
                        or metadata != previous['checkpoint_metadata']):
                    raise ValueError('Receiver checkpoint metadata or SGLang settings differ from Experiment A')
                conditions = ('matched', 'mismatched')
            for condition in conditions:
                out = root / condition
                cmd = [sys.executable, '-u', '-m', 'eval.no_comm', '--config', str(CONFIG),
                       '--receiver-checkpoint', str(checkpoint), '--sglang-url', url, '--out-dir', str(out)]
                if args.smoke:
                    cmd += ['--limit', str(args.smoke)]
                elif args.container_inputs:
                    cmd += ['--container-inputs', str(args.container_inputs), '--plan-condition', condition]
                elif condition != 'no_comm':
                    cmd += ['--sender-plans', str(args.plans), '--plan-condition', condition]
                print(f'{name}/{condition}: started', flush=True)
                start = time.monotonic()
                with (root / f'{condition}.log').open(log_mode) as eval_log:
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


def verify_container_inputs(path, config, rows):
    if sha256_file(Path(config['data']['eval_tasks']['output_path'])) != DATA_SHA:
        raise ValueError('Task input differs from the published Experiment A input')
    original_plans = ARCHIVE / 'full_plans.json'
    if sha256_file(original_plans) != PLAN_SHA:
        raise ValueError('Archived plans differ from the published Experiment A plans')
    plan_containers = {item['id']: item['container'] for item in json.loads(original_plans.read_text())['plans']}
    archived_items = [json.loads(line) for line in path.read_text().splitlines()]
    if {item['id']: item['container'] for item in archived_items} != plan_containers:
        raise ValueError('Archived container names differ from the ones supplied to Experiment A')
    _, mapping = container_controls(path, rows, 'mismatched', 42)
    if mapping_sha256(mapping) != MAPPING_SHA:
        raise ValueError('Mismatch mapping differs from the published Experiment A mapping')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', type=int, help='run this many no-communication episodes per receiver')
    mode.add_argument('--plans', type=Path, help='validated plans for full 140-game evaluation')
    mode.add_argument('--container-inputs', type=Path, help='archived sender inputs for container hints only')
    parser.add_argument('--image', default=IMAGE)
    parser.add_argument('--port', type=int, default=31127)
    parser.add_argument('--mem-fraction', type=float, default=0.45)
    parser.add_argument('--startup-timeout', type=int, default=900, help='seconds to allow for model loading and warmup')
    args = parser.parse_args()
    if args.startup_timeout <= 0:
        parser.error('--startup-timeout must be positive')
    config = load_config(CONFIG)
    rows = validate_step0_rows(config)
    if args.plans:
        args.plans = args.plans.resolve()
        planning_controls(args.plans, rows, 'matched', 42)
    elif args.container_inputs:
        args.container_inputs = args.container_inputs.resolve()
        verify_container_inputs(args.container_inputs, config, rows)
    elif not 1 <= args.smoke < len(rows):
        parser.error('--smoke must be between 1 and 139')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=bool(args.container_inputs))
    hub = Path.home() / '.cache/huggingface/hub'
    base = config['model']['receiver']
    base_path = hub / ('models--' + base['name_or_path'].replace('/', '--')) / 'snapshots' / base['revision']
    fine_path = Path(config['data']['paths']['run_dir']) / 'receiver_train/full_seed0/receiver_step0_frozen'
    for label, checkpoint, mount in [('base', base_path, hub), ('finetuned', fine_path, fine_path)]:
        evaluate(args, label, checkpoint, mount)


if __name__ == '__main__':
    main()
