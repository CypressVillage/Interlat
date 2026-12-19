import unittest
from types import SimpleNamespace

import torch

from .channel import deserialize, serialize
from .data import prompt
from .evaluate import score
from .translator import XKV, pack, unpack


class TestXKV(unittest.TestCase):
    def test_unequal_lengths_depths_and_heads(self):
        torch.manual_seed(0)
        src = SimpleNamespace(num_hidden_layers=3, num_key_value_heads=2, head_dim=8)
        dst = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=1, head_dim=4)
        tr = XKV(src, dst, width=16, slots=2)
        s = tuple(torch.randn(3, 2, 7, 8) for _ in range(2))
        r = tuple(torch.randn(2, 1, 5, 4) for _ in range(2))
        self.assertEqual(tr.send(s).shape, (2, 3, 2, 2, 8))
        initial = unpack(tr.cache_project(pack(s), pack(r)))
        for value, ref in zip(initial, r):
            self.assertTrue(torch.equal(value, ref))
        with torch.no_grad():
            tr.output.weight.normal_(std=.01)
        k, v = tr(s, r)
        (k.square().mean()+v.square().mean()).backward()
        for p in (tr.send.query, tr.receive.query, tr.align.weight, tr.gate.weight):
            self.assertGreater(p.grad.norm().item(), 0)
        self.assertFalse(torch.equal(k, tr(tuple(torch.zeros_like(x) for x in s), r)[0]))

    def test_payload(self):
        x = torch.randn(2, 28, 8, 1, 128, dtype=torch.bfloat16)
        raw = serialize(x)
        self.assertEqual(len(raw), 114688)
        self.assertTrue(torch.equal(x, deserialize(raw, x.shape, 'cpu')))
        with self.assertRaises(ValueError):
            deserialize(raw[:-1], x.shape, 'cpu')

    def test_visibility(self):
        row = {'question': 'where?', 'sender': [('s','left')],
               'receiver': [('r','right')], 'answer': 'secret'}
        for side, hidden in [('sender','right'), ('receiver','left')]:
            text = prompt(row, side)
            self.assertIn('where?', text)
            self.assertNotIn(hidden, text)
            self.assertNotIn('secret', text)

    def test_metrics(self):
        self.assertEqual(score('The Cat!', 'cat'), (1, 1))
        self.assertEqual(score('yes indeed', 'yes'), (0, 0))
        self.assertEqual(score('blue cat', 'cat'), (0, 2/3))
        self.assertEqual(score('', 'cat'), (0, 0))
