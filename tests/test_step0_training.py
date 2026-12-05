"""CPU regression checks for the approved Step 0 training safeguards."""
import math
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from train.train_step0_receiver import attach_lora, lr_for_update, token_nll_sum


class Step0TrainingTests(unittest.TestCase):
    def test_learning_rate_schedule(self):
        total, warmup, peak = 7953, math.ceil(7953 * 0.04), 1e-4
        rates = [lr_for_update(i, total, warmup, peak) for i in range(1, total + 1)]
        self.assertAlmostEqual(rates[0], peak / warmup)
        self.assertAlmostEqual(rates[warmup - 1], peak)
        self.assertTrue(all(0 < x <= peak * (1 + 1e-12) for x in rates))
        self.assertTrue(all(a <= b for a, b in zip(rates[:warmup], rates[1:warmup])))
        self.assertTrue(all(a >= b for a, b in zip(rates[warmup:], rates[warmup + 1:])))
        self.assertLess(rates[-1], peak * 1e-6)

    def test_response_loss_freezing_and_merge(self):
        torch.manual_seed(0)
        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, max_position_embeddings=64))
        model, trainable = attach_lora(base, dict(lora_rank=2, lora_alpha=4, lora_dropout=0.0))
        encoded = ([1, 2, 3, 4, 5], 3)
        model.eval()
        actual = token_nll_sum(model, encoded, 'cpu')
        labels = torch.tensor([[-100, -100, -100, 4, 5]])
        expected = model(input_ids=torch.tensor([encoded[0]]), labels=labels).loss * 2
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if n not in trainable))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable.values()))
        torch.optim.AdamW(trainable.values(), lr=1e-3).step()
        with torch.inference_mode():
            before = model(input_ids=torch.tensor([encoded[0]])).logits
            merged = model.merge_and_unload(safe_merge=True).eval()
            after = merged(input_ids=torch.tensor([encoded[0]])).logits
        torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
