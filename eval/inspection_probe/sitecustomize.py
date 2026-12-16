"""Read-only Docker mount: observe SGLang 561c8f3 without changing the image.

On the single scheduler worker, queue CUDA events on the actual forward stream.
Read them only at the end of the request, before the final response is sent.
No per-token CPU barrier. Neither model arguments nor results are changed.
"""
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sys


_pending = {}


def _rid(batch):
    ids = getattr(batch, 'rids', None)
    if ids and len(ids) == 1 and re.fullmatch(r'inspect_[0-9a-f]{32}', ids[0]):
        return ids[0]


def _instrument_runner(module):
    import torch

    runner = module.ModelRunner
    forward, sample = runner.forward, runner.sample

    def observe_forward(self, forward_batch, *args, **kwargs):
        rid = _rid(forward_batch)
        if not rid:
            return forward(self, forward_batch, *args, **kwargs)
        mode = forward_batch.forward_mode
        if mode.is_extend():
            if rid in _pending or forward_batch.batch_size != 1:
                raise RuntimeError('Inspection requires one unchunked prompt per request')
            _pending[rid] = (int(forward_batch.extend_num_tokens), [])
        elif not mode.is_decode():
            raise RuntimeError('Unexpected inspection forward mode')
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        _pending[rid][1].append(events)
        events[0].record()
        result = forward(self, forward_batch, *args, **kwargs)
        events[1].record()
        return result

    def observe_sample(self, logits_output, forward_batch):
        rid = _rid(forward_batch)
        result = sample(self, logits_output, forward_batch)
        if rid:
            _pending[rid][1][-1][2].record()
        return result

    runner.forward, runner.sample = observe_forward, observe_sample


def _measure(steps, n):
    # SGLang may already have run one additional forward in its overlap loop.
    if not 1 <= n <= len(steps) <= n + 1:
        raise RuntimeError('Forward count does not match the completed request')
    steps[-1][2].synchronize()
    return {'forward_steps_ms': [start.elapsed_time(end) for start, end, _ in steps],
            'model_ms': steps[0][0].elapsed_time(steps[n - 1][2])}


def _instrument_streamer(module):
    streamer = module.SchedulerOutputStreamer
    original = streamer.stream_output

    def stream_output(self, reqs, *args, **kwargs):
        for req in reqs:
            if req.rid in _pending and req.finished() and not req.finished_output:
                extended, steps = _pending.pop(req.rid)
                n = len(req.output_ids_through_stop)
                row = dict(rid=req.rid, extended=extended, generated=n, **_measure(steps, n))
                path = Path(os.environ['INSPECTION_EVENTS']) / (req.rid + '.json')
                with path.open('x') as f:
                    json.dump(row, f, allow_nan=False)
        return original(self, reqs, *args, **kwargs)

    streamer.stream_output = stream_output


class _ProbeFinder:
    """Delay patching until normal imports, including in spawned workers."""
    hooks = {
        'sglang.srt.model_executor.model_runner': _instrument_runner,
        'sglang.srt.managers.scheduler_components.output_streamer': _instrument_streamer,
    }

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.hooks:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module

        def load(module):
            execute(module)
            self.hooks[fullname](module)

        spec.loader.exec_module = load
        return spec


if os.environ.get('INSPECTION_EVENTS'):
    sys.meta_path.insert(0, _ProbeFinder())
