import json
from pathlib import Path
import unittest

import torch

from .separation import objective, swap_evidence


class TestSeparation(unittest.TestCase):
    def test_ranking(self):
        for pos, neg, value, grad in [(1., 1., 1.2, (2., -1.)),
                                      (1., 1.5, 1., (1., 0.)),
                                      (1., .5, 1.7, (2., -1.))]:
            p, n = (torch.tensor(x, requires_grad=True) for x in (pos, neg))
            loss, _ = objective(p, n, .2, 1.)
            loss.backward()
            self.assertAlmostEqual(loss.item(), value, places=5)
            self.assertEqual((p.grad.item(), n.grad.item()), grad)

    def test_negative(self):
        row = dict(id=1, question='q', receiver=['A'], sender=['B'])
        donor = dict(id=2, question='other', receiver=['C'], sender=['D'])
        self.assertEqual(swap_evidence(row, donor), dict(row, sender=['D']))
        self.assertEqual(row['sender'], ['B'])
        with self.assertRaises(ValueError):
            swap_evidence(row, row)

    def test_control(self):
        d, f = [json.loads(Path(__file__).with_name('configs').joinpath(f'kvloom-{k}.json').read_text())
                for k in ('d', 'f')]
        self.assertEqual(f.pop('separation'), dict(margin=.2, weight=1.))
        self.assertEqual(d, f)
