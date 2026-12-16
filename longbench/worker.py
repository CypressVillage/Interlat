"""Offline GPU worker. Only one anonymous token sequence per request."""
import json
import sys
from time import perf_counter

import torch
import transformers


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def emit(**record):
    print('QA:' + json.dumps(record, allow_nan=False), flush=True)


def measure(model, ids, limit, pure_first):
    x = torch.tensor([ids], device='cuda')
    if len(ids) + limit > model.config.max_position_embeddings:
        raise ValueError('Context overflow')

    def forward(tokens, cache=None):
        return model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def pure():
        start = stamp()
        out = forward(x)
        elapsed = stamp() - start
        if out.past_key_values.get_seq_length() != len(ids):
            raise ValueError('Partial standalone prefill')
        return elapsed * 1000

    def generate():
        start = stamp()
        out = forward(x)
        boundary = stamp()
        tokens = []
        for i in range(limit):
            token = out.logits[:, -1, :].argmax(-1, keepdim=True)
            tokens.append(token.item())
            if i == 0:
                first = stamp()
            if tokens[-1] in model.generation_config.eos_token_id or i + 1 == limit:
                break
            out = forward(token, out.past_key_values)
        end = stamp()
        length = out.past_key_values.get_seq_length()
        return dict(output_ids=tokens, cache_length=length, prefill_ms=(boundary-start)*1000,
                    ttft_ms=(first-start)*1000, decode_ms=(end-boundary)*1000,
                    total_ms=(end-start)*1000)

    if pure_first is True:
        elapsed = pure()
    result = generate()
    if pure_first is not None:
        result.update(pure_first=pure_first, pure_ms=elapsed if pure_first else pure())
    return dict(result, input_ids=x[0].tolist(), limit=limit,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    start = stamp()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        '/model', local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).cuda().eval().requires_grad_(False)
    loaded = stamp()
    if (any(p.requires_grad or p.dtype != torch.bfloat16 for p in model.parameters())
            or model.config._attn_implementation != 'sdpa' or model.config.max_position_embeddings != 32768
            or model.generation_config.eos_token_id != [151645, 151643]):
        raise ValueError('Unexpected model configuration')
    for n in (64, 9216):
        measure(model, [1234] * n, 6, True)
    emit(load_s=loaded-start, warmup_s=stamp()-loaded, python=sys.version, torch=torch.__version__,
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), transformers=transformers.__version__)
    for line in sys.stdin:
        emit(**measure(model, **json.loads(line)))


if __name__ == '__main__':
    main()
