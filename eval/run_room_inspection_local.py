"""GB10: run or resume one inspection stage. Run via uv from code/."""
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from configs.config import CODE_ROOT
from eval.inspection_timing import TimedReceiver, timed_rollout, timing_docker_args
from eval.no_comm import initial_history, save_json, step0_generator
from eval.room_inspection import (ALL, ARCHIVE, ARMS, BASELINES, IMAGE, PILOT, ROOT,
    check, inputs, message, provenance, read_json, require, run_arm, summaries, weights)
from eval.run_information_asymmetry_local import wait_for_server
from eval.sglang_backend import SERVER_FIELDS


def pilot_gate(root):
    report = read_json(root / 'audit.json')
    files = {f'{name}/{arm}/complete.json' for name in BASELINES for arm in ARMS}
    files.update({'sender/32/complete.json', 'sender/128/complete.json'})
    require(report['passed'] is True and report['stage'] == 'pilot' and report['episodes'] == 200
            and report['summaries'] == 40 and set(report['complete_sha256']) == files,
            'Full evaluation requires the successful independent pilot audit')
    for name, sha in report['complete_sha256'].items():
        check(root / name, sha)


@contextmanager
def monitor(folder):
    """Sample device-wide utilization and process IDs. Do not control other jobs."""
    with (folder / 'gpu.csv').open('w') as gpu, (folder / 'apps.csv').open('w') as apps:
        procs = []
        try:
            for query, stream in [('--query-gpu=timestamp,name,utilization.gpu,power.draw,temperature.gpu', gpu),
                                  ('--query-compute-apps=timestamp,pid,process_name,used_memory', apps)]:
                procs.append(subprocess.Popen(['nvidia-smi', query, '--format=csv', '-l', '10'],
                                              stdout=stream, stderr=subprocess.STDOUT))
            yield
        finally:
            for proc in procs:
                if proc.poll() is not None:
                    print(f'Monitor exited {proc.returncode}: {proc.args}', flush=True)
                else:
                    proc.terminate()
                proc.wait(timeout=15)


def docker_command(root, attempt, name, port):
    # Reuse the exact historical command only after pinning its bytes. Replace
    # its per-launch fields and add the probe before the pinned image ID.
    file = ARCHIVE / 'receiver_full' / name / 'server_command.json'
    check(file, {'base': 'a3268c2efb515be664a79891e307eeca93dfe510e04256a09dff6a0336fa0bb6',
                 'finetuned': '0f64f5efaa2b238f7489a349a2c6fff678bcc94cb575ea212f96cc6233334ba6'}[name])
    command = read_json(file)
    command[command.index('--name') + 1] = f'inspect-{name}-{attempt.name}'
    command[command.index('--cidfile') + 1] = str(attempt / 'container.id')
    command[command.index('--port') + 1] = str(port)
    i = command.index('febfb971c735')
    return command[:i] + ['--pull=never', *timing_docker_args(root), IMAGE] + command[i + 1:]


@contextmanager
def receiver(root, name, config, history, attempt, port):
    attempt.mkdir(parents=True)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', port))
    cmd = docker_command(root, attempt, name, port)
    save_json(attempt / 'server_command.json', cmd)
    inference = config['inference']
    checkpoint = Path(inference['model_path'])
    start = time.monotonic()
    with (attempt / 'server.log').open('x') as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            info = wait_for_server(server, inference['url'], 1800)
            ready = time.monotonic()
            save_json(attempt / 'server_info.json', info)
            require(all(info.get(k) == inference[k] for k in SERVER_FIELDS), 'Server differs from Experiment A')
            engine = TimedReceiver(inference['url'], checkpoint, inference['dtype'], root)
            settings = config['settings']
            generate = step0_generator(checkpoint, engine, settings['evaluation'])
            warmup = engine.warmup(generate, history)
            save_json(attempt / 'warmup.json', {'startup_s': ready - start,
                      'client_setup_and_warmup_s': time.monotonic() - ready, 'requests': warmup})

            def run(row, plan):
                record = timed_rollout(engine, generate, row, settings, plan)
                record['attempt'] = attempt.name
                return record
            yield run
        finally:
            cid = attempt / 'container.id'
            if cid.is_file() and server.poll() is None:
                subprocess.run(['docker', 'stop', '--time', '10', cid.read_text().strip()],
                               timeout=45, check=False)
            server.wait(timeout=60)


def stage_run(stage, port, attempt):
    if stage.name == 'full':
        pilot_gate(stage.parent / 'pilot')
    rows, rooms, mapping, archive = inputs()
    ids = PILOT if stage.name == 'pilot' else ALL
    rows = [row for row in rows if row['id'] in ids]
    configs = {name: provenance(stage, name, ids, baseline, mapping, weights(name, baseline),
                               f'http://127.0.0.1:{port}') for name, baseline in archive.items()}
    sender = [sys.executable, '-u', '-m', 'data_collection.inspection_sender', '--out', str(stage / 'sender')]
    if stage.name == 'pilot':
        sender.extend(['--ids', *ids])
    save_json(attempt / 'sender_command.json', sender)
    subprocess.run(sender, cwd=CODE_ROOT, check=True)
    texts, hashes = summaries(stage, ids, rooms)
    for name, config in configs.items():
        root = stage / name
        arms = {arm: dict(config, communication=arm, summaries_sha256=hashes.get(arm)) for arm in ARMS}
        pending = [arm for arm in arms if not run_arm(root / arm, arms[arm], rows, rooms, texts)]
        if not pending:
            print(f'{name}: all receipts verified; no server needed', flush=True)
            continue
        history = initial_history(rows[0], step0=True)
        history[-1]['content'] += '\n\n' + message('log', ids[0], rooms, mapping, texts)[2]
        print(f'{name}: starting dedicated server', flush=True)
        with receiver(root, name, config, history, root / 'attempts' / attempt.name, port) as run:
            for arm in pending:
                run_arm(root / arm, arms[arm], rows, rooms, texts, run)
    require(summaries(stage, ids, rooms) == (texts, hashes), 'Sender changed during evaluation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'full'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--port', type=int, default=31137)
    args = parser.parse_args()
    stage = args.root.resolve() / args.stage
    require(stage.is_relative_to(CODE_ROOT / 'data/runs') and stage.parent != ARCHIVE, 'Use a new run root')
    attempt = stage / 'attempts' / uuid4().hex
    attempt.mkdir(parents=True)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    with (CODE_ROOT / 'data/runs/.inspection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.time()
        save_json(attempt / 'invocation.json', {'argv': sys.argv, 'started': start})
        try:
            with monitor(attempt):
                stage_run(stage, args.port, attempt)
        except BaseException as exc:
            save_json(attempt / 'failed.json', {'error': repr(exc), 'ended': time.time()})
            raise
        save_json(attempt / 'finished.json', {'ended': time.time()})
        print(f'{stage}: ready for independent audit', flush=True)


if __name__ == '__main__':
    main()
