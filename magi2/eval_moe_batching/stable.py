"""Optional numerical control: hold the GEMM M dimension fixed in the DiT.

This changes neither the sequence boundaries nor the token rows sent over EP.
Zero rows exist only inside individual pointwise linear calls and are discarded
before any routing, attention or recurrent state. A separate experiment ID keeps
this slower control out of the serving curve.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F


@contextmanager
def fixed_linear(tile=2048):
    original = F.linear
    config = torch.backends.cuda.matmul
    reduced = config.allow_bf16_reduced_precision_reduction

    def tiled(x, weight, bias=None):
        if x.ndim != 2 or not x.numel() or x.dtype not in (torch.bfloat16, torch.float32):
            return original(x, weight, bias)
        output = x.new_empty((x.shape[0], weight.shape[0]))
        for start in range(0, len(x), tile):
            piece = x[start : start + tile].contiguous()
            count = len(piece)
            if count < tile:
                piece = F.pad(piece, (0, 0, 0, tile - count))
            output[start : start + count].copy_(original(piece, weight, bias)[:count])
        return output

    config.allow_bf16_reduced_precision_reduction = False
    F.linear = tiled
    try:
        yield
    finally:
        F.linear = original
        config.allow_bf16_reduced_precision_reduction = reduced
