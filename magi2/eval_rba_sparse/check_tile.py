"""Compare chunked and whole expert projections on real first-layer weights, eight ranks."""

import json
import os

import torch
from inference.infra import parallel
from magi_sparse.protect import neon_long
from safetensors import safe_open
from torch.nn.functional import grouped_mm

from measure import OUT, WORK, save, sha


def weights(rank):
    path = WORK / "ckpt/base"
    keys = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    expert = type("Bank", (), {})()
    for name in ("W_gate_up", "W_down"):
        k = "block.layers.2.mlp.moe_mlp." + name
        with safe_open(path / keys[k], framework="pt") as f:
            value = f.get_slice(k)[rank * 512 : (rank + 1) * 512].cuda()
        assert value.is_contiguous() and value.dtype == torch.bfloat16
        setattr(expert, name, value)
    assert expert.W_gate_up.shape == (512, 4096, 512)
    return expert


def complete(xs, ids, expert):
    inputs, ends, inv = neon_long.neon_seg.bucket(xs, ids, 2, 1024, 8)
    layout = neon_long.neon_tile.make_map(ends, inputs.size(0))
    hidden = neon_long.neon_tile.project(
        inputs, expert.W_gate_up, ends, layout, True, 256, 128, 2, 8, 2
    )
    del inputs
    return grouped_mm(hidden, expert.W_down.mT, offs=ends), inv


def check_direct(xs, ids, expert):
    """Compare 32k and 64k EP slices, including the inverse and top-k combine."""
    from types import SimpleNamespace

    from rba_magi2.kernels import ap_gatedirect

    class Bank:
        num_experts = 256
        top_k = 8

        def _experts(self, *args):
            raise AssertionError("Unexpected gatedirect fallback")

    ap_gatedirect.install(SimpleNamespace(MultiHeadMoE=Bank))
    bank = Bank()
    bank.W_gate_up, bank.W_down = expert.W_gate_up, expert.W_down
    n = 343240
    x = torch.cat((xs, xs[: n - len(xs)]))
    ids = torch.cat((ids, ids[:, : n - ids.size(1)]), dim=1)
    p = torch.softmax(ids.float() / 128, dim=-1)
    assert len(x) * 16 * 512 >= 2**31
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    y = bank._experts(x, p, ids)
    small = torch.cuda.max_memory_allocated() - before
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    z = torch.cat(
        [
            bank._experts(
                x[i : i + 65536],
                p[:, i : i + 65536].contiguous(),
                ids[:, i : i + 65536].contiguous(),
            )
            for i in range(0, n, 65536)
        ]
    )
    large = torch.cuda.max_memory_allocated() - before
    assert torch.isfinite(y).all() and small < large
    return {
        "rows": n,
        "elements": y.numel(),
        "different_bf16": int((y.view(torch.int16) != z.view(torch.int16)).sum()),
        "extra_32k_bytes": small,
        "extra_64k_bytes": large,
    }


@torch.no_grad()
def compare():
    import sysconfig

    assert (
        os.environ["B1_RESERVED"]
        == os.environ["CUDA_VISIBLE_DEVICES"]
        == "0,1,2,3,4,5,6,7"
    )
    assert "sm100-32k" in neon_long.__file__
    include = WORK / "headers" / sysconfig.get_path("include").lstrip("/")
    if include.exists():
        os.environ["CPATH"] = str(include)
    device = parallel.init_distributed()
    rank = parallel.rank()
    assert parallel.world_size() == 8 and torch.cuda.get_device_capability() == (10, 0)
    expert = weights(rank)
    n = 227824
    gen = torch.Generator(device=device).manual_seed(42 + rank)
    xs = torch.randn((n, 2, 512), device=device, dtype=torch.bfloat16, generator=gen)
    # Synthetic top-8 IDs. Compare every contribution in route order, before reduction.
    scores = torch.rand((2, n, 256), device=device, generator=gen)
    scores[:, :, 0] *= 1.1
    ids = scores.topk(8, dim=-1).indices.int().contiguous()
    del scores
    torch.cuda.reset_peak_memory_stats()
    y, inv = complete(xs, ids, expert)
    full = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    baseline = (
        torch.cuda.memory_allocated()
        - xs.nbytes
        - ids.nbytes
        - expert.W_gate_up.nbytes
        - expert.W_down.nbytes
    )
    z, inv2 = neon_long.tiled_experts(xs, ids, expert)
    tiled = torch.cuda.max_memory_allocated() - baseline
    mismatch = torch.zeros((), dtype=torch.long, device=device)
    for i in range(0, inv.numel(), 32768):
        j = slice(i, i + 32768)
        a = y.index_select(0, inv.flatten()[j])
        b = z.index_select(0, inv2.flatten()[j])
        mismatch += (a.view(torch.int16) != b.view(torch.int16)).sum()
    rec = {
        "rank": rank,
        "n": n,
        "seed": 42 + rank,
        "layer": 2,
        "elements": y.numel(),
        "routing": "synthetic top8; expert 0 boosted 1.1",
        "ids_sha": sha(ids.cpu().numpy().tobytes()),
        "different_bf16": int(mismatch),
        "whole_bytes": full,
        "tiled_bytes": tiled,
        "direct": check_direct(xs, ids, expert),
    }
    save(OUT / "tiles" / f"rank_{rank}.json", rec)
    print(rec, flush=True)
    parallel.barrier()
    torch.distributed.destroy_process_group()
    assert rec["different_bf16"] == rec["direct"]["different_bf16"] == 0


if __name__ == "__main__":
    compare()
