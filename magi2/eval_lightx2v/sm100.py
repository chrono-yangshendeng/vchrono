# SPDX-License-Identifier: Apache-2.0
# Based on ModelTC/LightX2V NVIDIA Sage2 (Apache 2.0) and SageAttention
# (copyright 2024 Jintao Zhang, Haofeng Huang). SM100 tile consumer and audit.
"""SM100 Triton port, not the Hopper WGMMA kernel.

Keep LightX2V's Q/K/V quantization, compact indices, correction and wave exchange.
Use three independent 64-row programs per Q192 tile. Each program sees just
one KV head. No token-square mask or fallback to dense attention.
"""

import collections
import math

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from lightx2v_kernel.nvidia.triton import sage_attn2_sparse as sparse
from lightx2v_kernel.nvidia.triton.sage_attn2 import balance
from lightx2v_kernel.nvidia.triton.sage_attn2.sm90 import prepare
from triton.tools.tensor_descriptor import TensorDescriptor as TD

stats = collections.Counter()
sessions = {}
plans = []
audits = {}
_planner = balance.plan


def plan(rates, tokens):
    moves, delta = _planner(rates, tokens)
    plans.append(
        {"tokens": tokens, "ms_per_wave": rates, "moves": moves, "delta": delta}
    )
    return moves, delta


balance.plan = plan


def reset():
    stats.clear()
    sessions.clear()
    plans.clear()
    audits.clear()


@triton.jit
def _attn(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    LC,
    Sink,
    IDs,
    Adj,
    Y,
    nq,
    nk,
    q_start,
    q_count,
    keep,
    SPARSE: tl.constexpr,
):
    block = tl.program_id(0)
    head = tl.program_id(1)
    row = q_start + block * 64
    i = row + tl.arange(0, 64)
    d = tl.arange(0, 128)
    valid = i < q_start + q_count
    q = Q.load([head, row, 0]).reshape(64, 128)
    qs = tl.load(QS + head * nq + i, mask=valid, other=0.0)
    # Q scales already include softmax scale / ln(2).
    m = tl.full([64], -1.0e9, tl.float32)
    norm = tl.zeros([64], tl.float32)
    acc = tl.zeros([64, 128], tl.float32)
    if SPARSE:
        idx = head * tl.cdiv(nq, 192) + block // 3
        boundary = tl.load(Adj + idx * 2).to(tl.int32)
        adjust = tl.load(Adj + idx * 2 + 1)
    for b in tl.range(0, keep, num_stages=3):
        if SPARSE:
            slot = idx * keep + b
            col = tl.load(IDs + slot).to(tl.int32) * 128
            # Apply the log2 video-mass correction exactly once before
            # the first conditioning block. The virtual sink is not shifted.
            m = m + tl.where(b == boundary, adjust, 0.0)
        else:
            slot = b
            col = b * 128
        k = K.load([col, 0])
        v = V.load([0, col])
        ks = tl.load(KS + slot)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
        score = qk.to(tl.float32) * (qs * ks)[:, None]
        logits = tl.where((col + d < nk)[None, :], score, -1.0e9)
        # log2(448): use the E4M3 dynamic range, with a float running sum.
        m_new = tl.maximum(m, tl.max(logits, 1) - 8.8073549)
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(logits - m_new[:, None])
        norm = norm * alpha + tl.sum(p, 1)
        # Undo the canonical V-layout permutation within each 16-token run.
        pv = tl.reshape(
            tl.permute(tl.reshape(p, (64, 8, 2, 4, 2)), (0, 1, 3, 2, 4)), (64, 128)
        )
        update = tl.dot(
            pv.to(tl.float8e4nv),
            tl.trans(v),
            out_dtype=tl.float32,
            max_num_imprecise_acc=128,
        )
        acc = acc * alpha[:, None] + update
        m = m_new
    center = tl.load(LC + head * nq + i, mask=valid, other=0.0)
    log_z = m * 0.6931471805599453 + tl.log(norm) + center
    weight = tl.sigmoid(log_z - tl.load(Sink + head)) / norm
    result = acc * weight[:, None] * tl.load(VS + d)[None, :]
    offset = ((i - q_start) * 8 + head) * 128
    tl.store(
        Y + offset[:, None] + d[None, :], result.to(tl.bfloat16), mask=valid[:, None]
    )


@triton.jit
def _audit(IDs, Mask, Errors, keep, nk, WIDTH: tl.constexpr):
    """Check the *selected* lists, not just the intent mask, on every invocation."""
    row = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    used = i < keep
    idx = tl.load(IDs + row * keep + i, mask=used, other=0).to(tl.int32)
    prev = tl.load(IDs + row * keep + i - 1, mask=used & (i > 0), other=-1).to(tl.int32)
    valid = used & (idx >= 0) & (idx < nk)
    pinned = tl.load(Mask + idx, mask=valid, other=False)
    hits = tl.sum(pinned.to(tl.int32), 0)
    errors = tl.sum(
        (used & ((idx <= prev) | ~valid | ((i == keep - 1) & (idx != nk - 1)))).to(
            tl.int32
        ),
        0,
    )
    tl.store(Errors + row * 2, errors)
    tl.store(Errors + row * 2 + 1, hits)


def audit(ids, mask, n):
    heads, tiles, keep = ids.shape
    key = (n, keep)
    if key not in audits:
        audits[key] = [mask, [], 0]
    entry = audits[key]
    check = ids.new_empty((heads * tiles, 2), dtype=torch.int32)
    _audit[(len(check),)](
        ids, mask, check, keep, mask.numel(), WIDTH=triton.next_power_of_2(keep)
    )
    entry[1].append(torch.stack([check[:, 0].sum(), check[:, 1].amin()]))
    entry[2] += len(check)


def evidence():
    masks = []
    for (n, keep), (mask, checks, rows) in audits.items():
        data = torch.stack(checks)
        invalid = int(data[:, 0].sum())
        least_hits = int(data[:, 1].amin())
        pinned = mask.nonzero().flatten().tolist()
        if invalid or least_hits != len(pinned):
            raise RuntimeError(
                f"compact KV list failed: invalid={invalid}, {least_hits}/{len(pinned)}"
            )
        masks.append(
            {
                "n": n,
                "nk": mask.numel(),
                "keep": keep,
                "pinned": pinned,
                "min_hits": least_hits,
                "bad_entries": invalid,
                "checked_lists": rows,
                "calls": len(checks),
            }
        )
    return {"calls": dict(stats), "masks": masks, "waves": list(plans)}


def launch(state, out, start, end, ids=None, scales=None, adj=None):
    assert (
        start % 192 == 0
        and out.is_contiguous()
        and out.shape == (1, end - start, 8, 128)
    )
    q = TD.from_tensor(state["q_int8"], [1, 64, 128])
    k = TD.from_tensor(state["k_int8"], [128, 128])
    v = TD.from_tensor(state["v_fp8"], [128, 128])
    nq = state["qo_len"]
    nk = state.get("kv_len", nq)
    keep = ids.size(-1) if ids is not None else triton.cdiv(nk, 128)
    _attn[(triton.cdiv(end - start, 64), 8)](
        q,
        k,
        v,
        state["q_scale"],
        state["k_scale"] if scales is None else scales,
        state["v_scale"],
        state["lse_correction"],
        state["sinks_f32"],
        ids,
        adj,
        out,
        nq,
        nk,
        start,
        end - start,
        keep,
        SPARSE=ids is not None,
        num_warps=4,
        num_stages=3,
    )


def groups(q, k, v, s, n):
    if not (
        q.is_cuda
        and torch.cuda.get_device_capability(q.device) == (10, 0)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and k.shape == v.shape
        and k.shape[1] in (1, 2)
        and q.shape[1] == 8 * k.shape[1]
        and q.shape[-1] == 128
        and s.numel() == q.shape[1]
        and 0 < n <= min(len(q), 1048576)
    ):
        raise ValueError(
            "SM100 port requires SP4/8, BF16, GQA 8:1, D=128, sinks and 1..1M valid tokens"
        )
    for h in range(k.shape[1]):
        sl = slice(8 * h, 8 * (h + 1))
        yield (
            sl,
            q[None, :n, sl].contiguous(),
            k[None, :n, h : h + 1].contiguous(),
            v[None, :n, h : h + 1].contiguous(),
            s.flatten()[sl],
        )


def run_sage(q, k, v, s, n, scale, group, *, use_triton, load_balance):
    assert use_triton
    stats["dense"] += 1
    out = torch.empty_like(q)
    for sl, qg, kg, vg, sg in groups(q, k, v, s, n):
        state = prepare(qg, kg, vg, scale, sg)
        y = torch.empty_like(qg)
        if load_balance:
            assert dist.get_world_size(group) == 8
            if n not in sessions:
                sessions[n] = balance.WaveBalance(group, q.device, n)
            scheduler = sessions[n]
            scheduler.run(state, y, launch)
            stats["wave"] += 1
            stats["donated"] += sum(
                t.end - t.start
                for t in scheduler.transfers
                if t.donor == scheduler.rank
            )
        else:
            launch(state, y, 0, n)
        out[:n, sl] = y[0]
    out[n:].zero_()
    return out


def sparse_sage(q, k, v, s, n, scale, *, sparsity, protected):
    stats["sparse"] += 1
    out = torch.empty_like(q)
    for sl, qg, kg, vg, sg in groups(q, k, v, s, n):
        state, qm, km = sparse.prepare(qg, kg, vg, scale, sg)
        ids, ks, correction = sparse._rank(
            qm, km, 8, n, sparsity, scale, protected, state["k_scale"]
        )
        del qm, km
        y = torch.empty_like(qg)
        launch(state, y, 0, n, ids, ks, correction)
        if protected is not None:
            audit(ids, protected, n)
        out[:n, sl] = y[0]
    out[n:].zero_()
    return out


def fa4(q, k, v, s, n, scale):
    from flash_attn.cute import flash_attn_func

    stats["fa4"] += 1
    y, lse = flash_attn_func(
        q[None, :n],
        k[None, :n],
        v[None, :n],
        softmax_scale=scale,
        causal=False,
        return_lse=True,
    )
    y = y[0]
    if s is not None:
        gain = torch.sigmoid(lse[0].T.float() - s.flatten().float())
        y = (y.float() * gain.unsqueeze(-1)).to(q.dtype)
    if n == len(q):
        return y
    out = torch.zeros_like(q)
    out[:n] = y
    return out


def validate_selector(device):
    """Separate stress check with two reference spans; first-frame I2AV isn't a reference span."""
    checks = []
    for lengths in [(18200, 431, 647, 1800, 5200), (3600, 420, 610, 200)]:
        for ratio in (0.8, 0.9, 0.95):
            n = sum(lengths)
            mask = sparse.protected_blocks(lengths, ratio, device)
            q = torch.randn((1, n, 8, 128), device=device, dtype=torch.bfloat16)
            k = q[:, :, :1].contiguous()
            state, qm, km = sparse.prepare(q, k, k, 128**-0.5, q.new_zeros(8))
            ids, _, _ = sparse._rank(
                qm, km, 8, n, ratio, 128**-0.5, mask, state["k_scale"]
            )
            pinned = mask.nonzero().flatten().tolist()
            hits = int(mask[ids.long()].sum(-1).amin())
            counts, offset = [], 0
            for length in lengths:
                span = range(offset // 128, math.ceil((offset + length) / 128))
                counts.append([sum(i in pinned for i in span), len(span)])
                offset += length
            assert bool((ids[..., -1] == len(mask) - 1).all()) and hits == len(pinned)
            checks.append(
                {
                    "lengths": lengths,
                    "ratio": ratio,
                    "keep": ids.size(-1),
                    "nk": len(mask),
                    "pinned_per_span": counts,
                    "min_hits": hits,
                    "pinned": pinned,
                }
            )
    return {"ok": True, "cases": checks}
