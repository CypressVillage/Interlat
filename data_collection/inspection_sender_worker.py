"""Isolated GPU process: stdin is a JSON array of unlabelled raw logs only."""

import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


PREFIX = 'INSPECTION_JSON:'
EOS = (151645, 151643)
PENALTY = 1.05  # Experiment A inherited this from the frozen generation_config.


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prompt_ids(tokenizer, template, log, limit):
    user = template.rstrip('\n').format(limit=limit, log=log)
    chat = tokenizer.apply_chat_template([{'role': 'user', 'content': user}],
                                         tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(chat, add_special_tokens=False)


def measure(model, ids, limit, penalty, sync, *, eos=EOS, pure_first=True,
            keep='logits_to_keep'):
    """Two independent full prefills; only the generation call selects tokens."""
    import torch

    def stamp():
        sync()
        return perf_counter()

    def forward(tokens, cache=None):
        return model(input_ids=tokens, past_key_values=cache, use_cache=True, **{keep: 1})

    def pure():
        start = stamp()
        output = forward(ids)
        elapsed = stamp() - start
        # Transformers 4.46 on the CPU host still returns a tuple; 5.x returns Cache.
        cache = output.past_key_values
        length = cache[0][0].shape[-2] if isinstance(cache, tuple) else cache.get_seq_length()
        if length != ids.shape[1]:
            raise ValueError('Incomplete prefill')
        return elapsed * 1000

    def generate():
        start = stamp()
        output = forward(ids)
        boundary = stamp()
        history = ids
        tokens = []
        for i in range(limit):
            scores = penalty(history, output.logits[:, -1, :].float())
            token = scores.argmax(dim=-1, keepdim=True)
            tokens.append(token.item())
            if tokens[-1] in eos or i + 1 == limit:
                break
            history = torch.cat((history, token), dim=1)
            output = forward(token, output.past_key_values)
        end = stamp()
        return tokens, dict(prefill_ms=(boundary - start) * 1000,
                            decode_ms=(end - boundary) * 1000, total_ms=(end - start) * 1000)

    if pure_first:
        pure_ms = pure()
    tokens, timing = generate()
    timing['pure_prefill_ms'] = pure_ms if pure_first else pure()
    return tokens, timing


def emit(**fields):
    print(PREFIX + json.dumps(fields, allow_nan=False), flush=True)


def main():
    logs = json.load(sys.stdin)
    if not logs or not all(type(log) is str and log for log in logs):
        raise ValueError('Expected raw inspection text only')
    limit = int(sys.argv[1])
    if limit not in (32, 128):
        raise ValueError('Invalid summary limit')
    template = Path('/blind_summary.txt').read_text()
    emit(event='initializing')
    import torch
    import transformers

    torch.manual_seed(0)
    sync = torch.cuda.synchronize
    sync()
    start = perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained('/model', local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        '/model', local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa',
    ).cuda().eval().requires_grad_(False)
    sync()
    load_ms = (perf_counter() - start) * 1000
    if (model.dtype != torch.bfloat16 or model.config._attn_implementation != 'sdpa'
            or tuple(model.generation_config.eos_token_id) != EOS
            or model.generation_config.repetition_penalty != PENALTY):
        raise ValueError('Unexpected frozen sender configuration')
    penalty = transformers.RepetitionPenaltyLogitsProcessor(PENALTY)
    emit(event='loaded', model_load_ms=load_ms, torch=torch.__version__, cuda=torch.version.cuda,
         transformers=transformers.__version__, gpu=torch.cuda.get_device_name(), python=sys.version)
    with torch.inference_mode():
        inputs = [prompt_ids(tokenizer, template, log, limit) for log in logs]
        if max(map(len, inputs)) + limit > model.config.max_position_embeddings:
            raise ValueError('Prompt would exceed model context')
        start = perf_counter()
        # Exercise both full-sequence and single-token paths before timing any record.
        for ids in (min(inputs, key=len), max(inputs, key=len)):
            measure(model, torch.tensor([ids], device='cuda'), min(8, limit), penalty, sync)
        sync()
        emit(event='ready', warmup_ms=(perf_counter() - start) * 1000)
        for i, ids in enumerate(inputs):
            pure_first = i % 2 == 0
            tokens, timing = measure(model, torch.tensor([ids], device='cuda'), limit,
                                     penalty, sync, pure_first=pure_first)
            emit(event='result', input_ids=ids, token_ids=tokens, timing=timing,
                 pure_first=pure_first, log_sha256=digest(logs[i].encode()))


if __name__ == '__main__':
    main()
