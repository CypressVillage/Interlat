"""XKV (arXiv:2608.20617), equations 3–14. One unpadded example at a time."""
import torch
from torch import nn
from transformers import DynamicCache
from rosetta.model.projector import Projector


def unpack(cache):
    # Transformers 5: layers contain [batch=1, heads, tokens, dim].
    if cache.layers[0].keys.size(0) != 1:
        raise ValueError('Use unpadded single-example microbatches')
    return tuple(torch.cat([getattr(layer, name) for layer in cache.layers])
                 for name in ('keys', 'values'))


class Pool(nn.Module):
    def __init__(self, config, slots):
        super().__init__()
        self.query = nn.Parameter(torch.randn(config.num_hidden_layers,
            config.num_key_value_heads, slots, config.head_dim) * .02)

    def forward(self, kv):
        k, v = kv
        scores = (self.query @ k.transpose(-1, -2)) / k.size(-1)**.5
        weights = scores.float().softmax(-1).to(v.dtype)
        return torch.stack([weights @ k, weights @ v])


class XKV(Projector):
    def __init__(self, source, target, width=128, slots=1):
        super().__init__()
        self.send = Pool(source, slots)
        self.receive = Pool(target, slots)
        ls, lr = source.num_hidden_layers, target.num_hidden_layers
        h, d = target.num_key_value_heads, target.head_dim
        features = 2 * slots * (source.num_key_value_heads * source.head_dim + h*d)
        self.align = nn.Identity() if ls == lr else nn.Linear(ls, lr)
        self.layer = nn.Parameter(torch.randn(lr, 1, width) * .02)
        self.down = nn.Sequential(nn.Linear(features, width), nn.Linear(width, 4*width),
                                  nn.GELU(), nn.Linear(4*width, width), nn.LayerNorm(width))
        self.mix = nn.TransformerEncoderLayer(width, 4, 4*width, dropout=0.,
            activation='gelu', batch_first=True, norm_first=True)
        self.query = nn.Linear(2*h*d, width)
        self.norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                nn.GELU(), nn.Linear(4*width, width))
        self.gate = nn.Linear(width, 2*h)
        self.output = nn.Linear(width, 2*h*d, bias=False)
        nn.init.zeros_(self.output.weight)

    @property
    def sender_query(self):
        return self.send.query

    def inject(self, message, target_kv):
        # message: [K/V, sender layers, heads, slots, dim]; align after transmission.
        k, v = target_kv
        l, h, n, d = k.shape
        aligned = self.align(message.movedim(1, -1)).movedim(-1, 1)
        pooled = (*aligned, *self.receive(target_kv))
        features = torch.cat([x.flatten(1) for x in pooled], -1)
        memory = self.mix((self.down(features) + self.layer[:, 0]).unsqueeze(0))
        raw = torch.cat([x.transpose(1, 2).flatten(2) for x in target_kv], -1)
        q = self.query(raw) + self.layer
        context, _ = self.cross(self.norm(q).reshape(1, l*n, -1), memory, memory,
                                need_weights=False)
        u = q + context.reshape_as(q)
        u = u + self.ff(u)
        gates = self.gate(u).sigmoid().view(l, n, 2, h, 1)
        delta = gates * self.output(u).view(l, n, 2, h, d)
        dk, dv = delta.permute(2, 0, 3, 1, 4).unbind()
        return k + dk.to(k.dtype), v + dv.to(v.dtype)

    def forward(self, source_kv, target_kv):
        return self.inject(self.send(source_kv), target_kv)

    def cache_project(self, source_kv_cache, target_kv_cache):
        return pack(self(unpack(source_kv_cache), unpack(target_kv_cache)))


def pack(kv):
    k, v = kv
    return DynamicCache(zip(k.split(1), v.split(1)))
