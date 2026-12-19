"""C2C RosettaModel with independent source/receiver prefix lengths."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rosetta.model.wrapper import RosettaModel

from .data import prompt
from .translator import XKV, unpack, pack


class Bridge(RosettaModel):
    def __init__(self, cfg):
        models, tokenizers = [], []
        for side in ('receiver', 'sender'):
            path = Path(cfg[side]).expanduser()
            tokenizers.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True)
            models.append(model.cuda().eval().requires_grad_(False))
        super().__init__(models, projector_list=[])
        self.tokens = tokenizers
        # Keep master parameters in FP32, even though Rosetta converts its initial list.
        self.kvloom = cfg.get('translator', 'xkv') == 'kvloom'
        self.public = 'public_weights' in cfg
        if self.kvloom:
            from .kvloom_adapter import KvloomAdapter
            module = KvloomAdapter(models[1].config, models[0].config, cfg)
        else:
            module = XKV(models[1].config, models[0].config, cfg['width'], cfg['slots'])
        self.projector_list.append(module.cuda())
        self.eval()

    @property
    def translator(self):
        return self.projector_list[0]

    def ids(self, tokens):
        return torch.tensor([tokens], device=self.device)

    @torch.no_grad()
    def prefill(self, row, side):
        idx = int(side == 'sender')
        tok = self.tokens[idx]
        if self.public:
            from kvloom.training.data import render_for_tokenizer
            text = render_for_tokenizer(row['example'], side='sharer' if idx else 'receiver', tokenizer=tok)
        else:
            text = prompt(row, side)
        if idx == 0 and not self.public:
            text = tok.apply_chat_template([{'role': 'user', 'content': text +
                '\nReturn only the short answer.'}], tokenize=False, add_generation_prompt=True,
                enable_thinking=False)
        ids = self.ids(tok.encode(text, add_special_tokens=bool(idx) and not self.public))
        prefix = ids if idx else ids[:, :-1]
        self.set_kv_cache_dict(idx, 0, None)
        cache = self.model_list[idx].model(input_ids=prefix, use_cache=True,
            past_key_values=self.kv_cache_dict[0][idx]).past_key_values
        del self.kv_cache_dict[0][idx]
        return cache, ids[:, -1:]

    def loss(self, example, check_identity=False):
        row, answer = example
        source, _ = self.prefill(row, 'sender')
        target, last = self.prefill(row, 'receiver')
        return self.answer_ce(source, target, last, answer, check_identity)

    def answer_ce(self, source, target, last, answer, check_identity=False):
        # cache_project builds a fresh prefix; only the new cache grows during decoding.
        tok = self.tokens[0]
        labels = self.ids(tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id])
        x = torch.cat([last, labels[:, :-1]], 1)
        with torch.autocast('cuda', torch.bfloat16, enabled=not self.kvloom):
            fused = self.translator.cache_project(source, target)
        # Only answer tokens contribute to CE. Never detach the translated prefix.
        logits = self(input_ids=x, past_key_values=fused, use_cache=True).logits
        if check_identity:
            original = self(input_ids=x, past_key_values=target, use_cache=True).logits
            torch.testing.assert_close(logits, original, atol=0, rtol=0)
        return torch.nn.functional.cross_entropy(logits[0].float(), labels[0])

    @torch.no_grad()
    def encode(self, row):
        source, _ = self.prefill(row, 'sender')
        with torch.autocast('cuda', torch.bfloat16, enabled=not self.kvloom):
            return self.translator.send(unpack(source)).contiguous()

    @torch.no_grad()
    def answer(self, row, message, limit):
        cache, x = self.prefill(row, 'receiver')
        if message is not None:
            with torch.autocast('cuda', torch.bfloat16, enabled=not self.kvloom):
                cache = pack(self.translator.inject(message, unpack(cache)))
        generated = []
        for _ in range(limit):
            out = self(input_ids=x, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            x = out.logits[:, -1].argmax(-1, keepdim=True)
            token = x.item()
            if token == self.tokens[0].eos_token_id:
                break
            generated.append(token)
        return self.tokens[0].decode(generated, skip_special_tokens=True), len(generated) == limit
