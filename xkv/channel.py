"""One payload per question. Shape, dtype and byte order agreed out of band."""
import sys
import torch


def serialize(message):
    if message.dtype not in (torch.bfloat16, torch.float32) or sys.byteorder != 'little':
        raise ValueError('Expected little-endian BF16 or FP32')
    return message.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def deserialize(payload, shape, device, dtype=torch.bfloat16):
    if dtype not in (torch.bfloat16, torch.float32) or len(payload) != dtype.itemsize * shape.numel():
        raise ValueError('Invalid payload size or dtype')
    return torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape).to(device)
