"""Per-request receiver timing, retaining Step 0 generation and rollout semantics.

model_ms: CUDA stream span from first forward start through the final useful
sample, including inter-step gaps. forward_ms: sum of useful forward spans,
excluding sampling. overlap_ms: any speculative work by the overlap scheduler
after the last useful sample. server_ms and http_ms are separate wall times,
including synchronization and probe output. Only the first turn uses SSE.
"""
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import requests

from eval.sglang_backend import SGLangError, SGLangReceiver


PROBE = Path(__file__).resolve().with_name('inspection_probe')
TOTALS = ('input_tokens', 'generated_tokens', 'model_ms', 'forward_ms', 'overlap_ms',
          'server_ms', 'http_ms')


def timing_docker_args(root: Path):
    events = root.resolve() / 'cuda_events'
    events.mkdir(parents=True, exist_ok=True)
    return ['--mount', f'type=bind,source={PROBE},target=/inspection_probe,readonly',
            '--mount', f'type=bind,source={events},target=/inspection_events',
            '-e', 'PYTHONPATH=/inspection_probe', '-e', 'INSPECTION_EVENTS=/inspection_events']


def _stream(response, rid, start):
    # Native SGLang default: cumulative token IDs. A coalesced first frame
    # cannot establish the latency of precisely one token; leave TTFT absent.
    result = ttft = None
    for line in response.iter_lines():
        if not line:
            continue
        if line == b'data: [DONE]' and result and result['meta_info'].get('finish_reason'):
            return result, ttft
        if not line.startswith(b'data: '):
            raise SGLangError('Unexpected receiver stream framing')
        arrival = perf_counter()
        item = json.loads(line[6:])
        if item.get('meta_info', {}).get('id') != rid or not item.get('output_ids'):
            raise SGLangError('Missing tokens or wrong request ID in receiver stream')
        if result is None and len(item['output_ids']) == item['meta_info']['completion_tokens'] == 1:
            ttft = (arrival - start) * 1000
        result = item
    raise SGLangError('Incomplete receiver stream')


def _timing(events, rid, meta, inputs, first, ttft, http_ms):
    data = json.loads((events / (rid + '.json')).read_text())
    n, cached = meta['completion_tokens'], meta['cached_tokens']
    steps = data['forward_steps_ms']
    if (meta['id'] != rid or data['rid'] != rid or meta['num_retractions'] != 0
            or type(n) is not int or not 1 <= n <= len(steps) <= n + 1 or data['generated'] != n
            or meta['prompt_tokens'] != inputs or type(cached) is not int or not 0 <= cached < inputs
            or (first and cached) or data['extended'] != inputs - cached):
        raise SGLangError('Inconsistent CUDA trace, prompt cache or receiver response')
    model, server = data['model_ms'], 1000 * meta['e2e_latency']
    useful = sum(steps[:n])
    if (not all(math.isfinite(v) and v > 0 for v in [*steps, model, server, http_ms])
            or useful > model + 0.01 or model > server + 1 or server > http_ms + 1
            or (ttft is not None and not steps[0] <= ttft <= http_ms)):
        raise SGLangError('Inconsistent receiver timing boundaries')
    return dict(rid=rid, input_tokens=inputs, generated_tokens=n, cached_tokens=cached,
                prefill_ms=steps[0], model_ms=model, forward_ms=useful, overlap_ms=sum(steps[n:]),
                server_ms=server, http_ms=http_ms, ttft_ms=ttft)


class TimedReceiver(SGLangReceiver):
    def __init__(self, base_url, checkpoint, dtype, root):
        super().__init__(base_url, checkpoint, dtype)
        self.events = Path(root) / 'cuda_events'

    def begin_episode(self, stream=True):
        # extra_key namespaces RadixKey, retaining prefix hits only within
        # this attempt. A resumed episode always starts with a fresh key.
        self.cache_key = uuid4().hex
        self.first = True
        self.stream = stream

    def warmup(self, generate_turn, history):
        turns = []
        for stream in (False, True):
            self.begin_episode(stream)
            turns.append(generate_turn(history))
        if any(turns[0][key] != turns[1][key] for key in ('input_ids', 'token_ids', 'stop_reason')):
            raise SGLangError('Streaming changed warmup generation')
        return [turn['timing'] for turn in turns]

    def _request(self, method, path, **kwargs):
        if path != '/generate':
            info = super()._request(method, path, **kwargs)
            if (info['max_running_requests'] != 1 or info['incremental_streaming_output']
                    or info['stream_interval'] != 1 or info['speculative_algorithm'] is not None
                    or not info['disable_cuda_graph'] or info['disable_radix_cache']):
                raise SGLangError('Unexpected SGLang timing configuration')
            self.context_length = info['context_length']
            return info
        rid = 'inspect_' + uuid4().hex
        body = kwargs['json']
        inputs = len(body['input_ids'])
        if inputs + body['sampling_params']['max_new_tokens'] >= self.context_length:
            raise SGLangError('Receiver prompt leaves insufficient generation budget')
        body.update(rid=rid, extra_key=self.cache_key, stream=self.first and self.stream)
        ttft = None
        try:
            start = perf_counter()
            if body['stream']:
                with requests.post(self.base_url + path, json=body, stream=True, timeout=(5, 180)) as response:
                    response.raise_for_status()
                    result, ttft = _stream(response, rid, start)
            else:
                result = super()._request(method, path, **kwargs)
            http_ms = (perf_counter() - start) * 1000
            self.last_timing = _timing(self.events, rid, result['meta_info'], inputs, self.first, ttft, http_ms)
            self.first = False
            return result
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise SGLangError(f'Invalid timed request {rid}: {error}') from error

    def generate(self, *args, **kwargs):
        result = super().generate(*args, **kwargs)
        result['timing'] = dict(self.last_timing, cache_key=self.cache_key)
        return result


class _TimedEnv:
    def __init__(self, env):
        self.env = env
        self.ms = {'reset': 0., 'step': 0., 'close': 0.}

    def _call(self, name, *args):
        start = perf_counter()
        result = getattr(self.env, name)(*args)
        self.ms[name] += (perf_counter() - start) * 1000
        return result

    def reset(self):
        return self._call('reset')

    def step(self, action):
        return self._call('step', action)

    def close(self):
        return self._call('close')


def timed_rollout(engine, generate_turn, row, config, plan):
    from eval import no_comm

    engine.begin_episode()
    make = no_comm.make_plain_tw_env
    env = None

    def make_timed(game):
        nonlocal env
        env = _TimedEnv(make(game))
        return env

    # Single-threaded rollout. Restore the existing environment factory even
    # when the service, timing probe or environment raises an exception.
    with patch.object(no_comm, 'make_plain_tw_env', make_timed):
        start = perf_counter()
        rec = no_comm.rollout(generate_turn, row, config, plan)
        wall = (perf_counter() - start) * 1000
    if rec['reason'] == 'execution_error':
        raise RuntimeError(f"Invalid inspection episode {row['id']}: {rec['error']}")
    turns = [turn['timing'] for turn in rec['turns']]
    first = turns[0]
    rec['timing'] = dict(first_input_tokens=first['input_tokens'], first_prefill_ms=first['prefill_ms'],
                         first_ttft_ms=first['ttft_ms'], env_ms=sum(env.ms.values()), env_parts_ms=env.ms,
                         episode_ms=wall, **{key: sum(t[key] for t in turns) for key in TOTALS})
    return rec
