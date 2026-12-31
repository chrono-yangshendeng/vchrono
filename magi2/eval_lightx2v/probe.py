"""Independent kernel evidence; no probe timings enter the scaling curves."""

import inspect
import os
import sys
import traceback

import torch
import torch.distributed as dist
import torch.nn.functional as F

from experiment import OUT, save


def measure(actual, expected):
    x, y = actual.float().flatten(), expected.float().flatten()
    return {
        "cos": F.cosine_similarity(x, y, dim=0).item(),
        "relative_l2": ((x - y).norm() / y.norm()).item(),
        "max_error": (x - y).abs().max().item(),
        "finite": bool(x.isfinite().all()),
    }


def reference(q, k, v, s, scale):
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    logits = torch.cat([scores, s.float()[:, None, None].expand(-1, len(q), 1)], -1)
    return torch.einsum("hqk,khd->qhd", logits.softmax(-1)[..., :-1], v.float())


def check_pruned(q, k, v, s, scale):
    """Small real cut, including the non-tile-aligned tail, against an explicit FP32 mask."""
    from lightx2v_kernel.nvidia.triton import sage_attn2_sparse as sp

    import sm100

    n = len(q)
    mask = sp.protected_blocks((n - 367, 195, 172), 0.8, q.device)
    state, qm, km = sp.prepare(q[None], k[None], v[None], scale, s)
    ids, _, corr = sp._rank(qm, km, 8, n, 0.8, scale, mask, state["k_scale"])
    bias = q.new_full((*ids.shape[:2], mask.numel()), -torch.inf, dtype=torch.float32)
    cnt, amount = corr.view(*ids.shape[:2], 2).unbind(-1)
    prefix = torch.arange(ids.size(-1), device=q.device) < cnt[..., None]
    bias.scatter_(
        2,
        ids.long(),
        prefix * amount[..., None] * torch.log(q.new_tensor(2.0, dtype=torch.float32)),
    )
    logits = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    logits += bias.repeat_interleave(192, dim=1).repeat_interleave(128, dim=2)[
        :, :n, :n
    ]
    norm = torch.cat([logits, s[:, None, None].expand(-1, n, 1)], dim=-1).softmax(-1)
    oracle = torch.einsum("hqk,khd->qhd", norm[..., :-1], v.float())
    actual = sm100.sparse_sage(q, k, v, s, n, scale, sparsity=0.8, protected=mask)
    return {**measure(actual, oracle), **sm100.evidence()}


def check_exchange(q, k, v, s, scale):
    """One forced, disjoint prefix. This is not a calibration or a speed measurement."""
    from lightx2v_kernel.nvidia.triton.sage_attn2 import balance

    import sm100

    state = sm100.prepare(q[None], k[None], v[None], scale, s)
    ordinary = torch.empty_like(q[None])
    actual = torch.empty_like(ordinary)
    sm100.launch(state, ordinary, 0, len(q))
    scheduler = balance.WaveBalance(dist.group.WORLD, q.device, len(q))
    if dist.get_rank() in (0, 1):
        scheduler.transfers = [balance.Transfer(0, 1, 0, 6 * 192)]
    dist.barrier()
    scheduler.run(state, actual, sm100.launch)
    return dict(forced_rows=1152, **measure(actual, ordinary))


def main(mode):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(backend="nccl", device_id=device)
    import lightx2v.common.ops
    import lightx2v.models.runners.magi2.magi2_runner  # noqa: F401 - exercise runner registration
    from flash_attn.cute import flash_attn_func
    from lightx2v.common.ops.attn.flashinfer_nvfp4 import flashinfer_nvfp4_with_sinks
    from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_mm_unavailable_reason
    from lightx2v.models.networks.magi2 import kernels as K
    from lightx2v_kernel.nvidia.triton import sage_attn2 as dense
    from lightx2v_kernel.nvidia.triton import sage_attn2_sparse as sparse

    props = torch.cuda.get_device_properties(device)
    name = os.environ["B2_RUN"]
    dest = OUT / "tests" / f"{name}.{rank}.json"
    info = {
        "gpu": props.name,
        "major": props.major,
        "minor": props.minor,
        "sms": props.multi_processor_count,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "mode": mode,
        "rank": rank,
        "fa4_signature": str(inspect.signature(flash_attn_func)),
    }
    if rank == 0:
        print(info, flush=True)
    save(dest, info)
    torch.manual_seed(442 + rank)
    scale = 128**-0.5
    n = 3077

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    q, k, v = rand(n, 8, 128), rand(n, 1, 128), rand(n, 1, 128)
    s = torch.arange(4, 12, dtype=torch.float32, device=device)
    K._ensure_triton_allocator(device)
    oracle = reference(q, k, v, s, scale)
    group = dist.group.WORLD

    def run(key, fn):
        try:
            x = fn()
            torch.cuda.synchronize()
            info[key] = measure(x, oracle) if isinstance(x, torch.Tensor) else x
        except Exception as exc:  # noqa: BLE001 - persist each backend's own exception
            info[key] = {"error": type(exc).__name__, "reason": str(exc)[:600]}
            traceback.print_exc()
        if rank == 0:
            print(key, info[key], flush=True)
        save(dest, info)

    if mode == "gates":
        run("fa3", lambda: K._run_fa_with_sinks(q, k, v, s, n, scale))
        run("gluon_supported", lambda: dense.is_supported(q, k, v, s))
        run(
            "negotiation",
            lambda: [
                x is not None
                for x in K.sage2_dispatch.get_backend(q, k, v, s, n, group, True)
            ],
        )
        run(
            "dense",
            lambda: K._run_sage_with_sinks(
                q, k, v, s, n, scale, group, use_triton=True
            ),
        )
        run("sparse", lambda: sparse.sage_attn2_sparse(q, k, v, s, n, scale))
        run("reduced_fp8", fp8_f16_accum_mm_unavailable_reason)
        run("nvfp4_attn", lambda: flashinfer_nvfp4_with_sinks(q, k, v, s, n, scale))

        # Packed E2M1, head dim 128, 8 local experts and one FP8 scale per 16 coefficients.
        def pack(rows, cols):
            return (
                torch.zeros((8, rows, cols // 2), dtype=torch.uint8, device=device),
                torch.ones((8, rows, cols // 16), device=device).to(
                    torch.float8_e4m3fn
                ),
            )

        w13, scale13 = pack(512, 128)
        w2, scale2 = pack(128, 256)
        gate = rand(1, 128, 8)
        run(
            "nvfp4_moe",
            lambda: K.magi2_mh_moe_ranked_op(
                rand(16, 1, 128),
                gate,
                gate.float(),
                rand(1, 8).float(),
                w13,
                w2,
                8,
                1.0,
                True,
                "sigmoid",
                1,
                8,
                scale13,
                scale2,
            ),
        )
    elif mode == "gluon-dense":
        # Below the eligibility check, do not patch CUDA capability or spoof SM count.
        run("launch", lambda: dense.sage_attn2_triton(q, k, v, s, n, scale))
    elif mode == "gluon-sparse":
        state, qm, km = sparse.prepare(q[None], k[None], v[None], scale, s)
        ids, scales, correction = sparse._rank(
            qm, km, 8, n, 0.0, scale, None, state["k_scale"]
        )
        out = torch.empty_like(q)

        def launch():
            sparse.launch_sparse(state, ids, out, scales, correction)
            return out

        run("launch", launch)
    elif mode == "port":
        from sm100 import fa4, run_sage, sparse_sage, validate_selector

        run("fa4", lambda: fa4(q, k, v, s, n, scale))
        run(
            "dense_port",
            lambda: run_sage(
                q, k, v, s, n, scale, group, use_triton=True, load_balance=False
            ),
        )
        run(
            "sparse_full",
            lambda: sparse_sage(q, k, v, s, n, scale, sparsity=0, protected=None),
        )
        run("selector", lambda: validate_selector(device))
        run("pruned_oracle", lambda: check_pruned(q, k, v, s, scale))
        run("forced_exchange", lambda: check_exchange(q, k, v, s, scale))
        assert info["fa4"]["cos"] > 0.9999
        assert (
            min(info[k]["cos"] for k in ("dense_port", "sparse_full", "pruned_oracle"))
            > 0.995
        )
        assert info["forced_exchange"]["max_error"] == 0
        assert info["selector"]["ok"]
    else:
        raise ValueError(mode)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
