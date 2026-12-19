"""Split the pinned kvloom translator at its pooled sender output, without rounding it."""
from pathlib import Path

import torch
from torch import nn
from kvloom.adapters.base import read_geometry
from kvloom.cache.bundle import CacheBundle
from kvloom.training.checkpoint import CheckpointMetadata, load_translator
from kvloom.translator.xkv.model import XKVConfig, XKVTranslator

from .translator import pack, unpack


def geometry(c):
    return read_geometry(c, layer_types=getattr(c, 'layer_types', None) or
                         ['full_attention'] * c.num_hidden_layers)


def bundle(cache):
    return CacheBundle.from_tensors(keys=[l.keys for l in cache.layers],
                                    values=[l.values for l in cache.layers])


class KvloomAdapter(nn.Module):
    def __init__(self, source, target, cfg):
        super().__init__()
        shapes = dict(sharer_geometry=geometry(source), receiver_geometry=geometry(target))
        config = XKVConfig.for_receiver(shapes['receiver_geometry'], num_slots=cfg['slots'])
        if config.latent_width != cfg['width']:
            raise ValueError('Inconsistent kvloom latent width')
        if 'public_weights' in cfg:
            path = Path(cfg['public_weights']).expanduser()
            meta = CheckpointMetadata.read(path)
            if (meta.sharer_model, meta.receiver_model, meta.training_dataset, meta.translator_config) != (
                    'meta-llama/Llama-3.2-3B-Instruct', 'Qwen/Qwen3-0.6B', 'hotpotqa_bridge', config):
                raise ValueError('Unexpected kvloom metadata')
            self.core = load_translator(path, **shapes)
        else:
            self.core = XKVTranslator(config=config, **shapes)

    @property
    def sender_query(self):
        return self.core.sharer_pooler.queries

    def cache_project(self, source, target):
        # Training uses the complete upstream forward; no serialization on this path.
        delta = self.core(bundle(source), bundle(target))
        k, v = unpack(target)
        return pack((k + torch.cat(delta.delta_keys), v + torch.cat(delta.delta_values)))

    def send(self, kv):
        pooled = self.core.sharer_pooler(*(x[None].float() for x in kv))
        return torch.stack([x[0] for x in pooled])

    def inject(self, message, kv):
        k, v = (x[None].float() for x in kv)
        aligned = [self.core.layer_map(x[None]) for x in message]
        memory = self.core.memory(*aligned, *self.core.receiver_pooler(k, v))
        delta = self.core.retrieval(k, v, memory)
        return tuple(x + d[0].to(x.dtype) for x, d in zip(kv, delta))
