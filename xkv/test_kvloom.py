import unittest
from types import SimpleNamespace

import torch
from .kvloom_adapter import KvloomAdapter
from .channel import serialize, deserialize
from .translator import pack, unpack


class TestKvloom(unittest.TestCase):
    def test_public_architecture(self):
        torch.manual_seed(0)
        geometry = dict(num_hidden_layers=28,num_key_value_heads=8,head_dim=128)
        a,b = [SimpleNamespace(**geometry,hidden_size=w) for w in (3072,1024)]
        tr = KvloomAdapter(a,b,dict(slots=3,width=128))
        self.assertEqual(tr.core.trainable_parameters(),2688400)
        s,r = [tuple(torch.randn(28,8,n,128,dtype=torch.bfloat16) for _ in range(2)) for n in (7,5)]
        torch.testing.assert_close(unpack(tr.cache_project(pack(s),pack(r))),r,rtol=0,atol=0)
        with torch.no_grad():
            tr.core.retrieval.key_head.weight.normal_(std=.01)
            tr.core.retrieval.value_head.weight.normal_(std=.01)
        direct = unpack(tr.cache_project(pack(s),pack(r)))
        msg = tr.send(s)
        payload = serialize(msg)
        self.assertEqual(len(payload),688128)
        wire = deserialize(payload,msg.shape,msg.device,msg.dtype)
        torch.testing.assert_close(tr.inject(wire,r),direct,rtol=0,atol=0)
        sum(t.float().square().mean() for t in direct).backward()
        self.assertGreater(tr.sender_query.grad.norm().item(),0)
