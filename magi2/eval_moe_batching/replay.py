"""Separate low/high-load GEMM replay on the actual activations and assignments.

Run only in an extra diagnostic process. No row from this pass is serving data.
For FP4 use FlashInfer's local-expert mask, retaining full token order, scores,
weights and launch tactics. For FP8 compact already routed 256-row tiles. The
normal unmodified call always runs last, and only it feeds the next layer.
"""

import importlib
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import torch

from check_env import save
from roofline import RIDGE


class Replay:
    def __init__(self, trace):
        self.trace = trace
        self.hooks = ExitStack()
        self.events = []
        self.wrappers = {}
        self.condition = None
        self.counts = None
        self.warm = set()

    def timed(self, fn, *args, **kwargs):
        if self.condition is None:
            return fn(*args, **kwargs)
        left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        left.record()
        output = fn(*args, **kwargs)
        right.record()
        self.events.append((self.trace.calls + 1, *self.condition, left, right))
        return output

    def track_gemm(self, module, name):
        original = getattr(module, name)

        @wraps(original)
        def call(*args, **kwargs):
            return self.timed(original, *args, **kwargs)

        self.hooks.enter_context(patch.object(module, name, call))

    def __enter__(self):
        from flashinfer import CuteDslMoEWrapper
        from sglang.kernels.ops.diffusion.gemm import magi2_moe_triton as fp8

        root = "flashinfer.fused_moe.cute_dsl"
        fi = importlib.import_module(root + ".fused_moe")
        bf = importlib.import_module(root + ".blackwell.moe_w4a16")
        self.track_gemm(fi, "blockscaled_contiguous_gather_grouped_gemm_act_fusion")
        self.track_gemm(fi, "blockscaled_contiguous_grouped_gemm_finalize_fusion")
        self.track_gemm(bf, "_run_grouped_gemm")
        live = CuteDslMoEWrapper.run

        @wraps(live)
        def run(wrapper, x, sf, ids, scores, *args, **kwargs):
            e, fmt = wrapper.num_experts, wrapper.quant_mode
            assert fmt in ("w4a16", "w4a4") and e == wrapper.num_local_experts
            key = (e, fmt)
            if key not in self.wrappers:
                self.wrappers[key] = CuteDslMoEWrapper(
                    num_experts=2 * e,
                    num_local_experts=e,
                    top_k=wrapper.top_k,
                    hidden_size=wrapper.hidden_size,
                    intermediate_size=wrapper.intermediate_size,
                    quant_mode=fmt,
                    use_cuda_graph=False,
                    use_fused_finalize=False,
                    swap_ab=False,
                    sf_vec_size=16,
                    device=wrapper.device,
                    activation_type=wrapper.activation_type.value,
                    swiglu_alpha=wrapper.swiglu_alpha,
                    swiglu_beta=wrapper.swiglu_beta,
                    swiglu_limit=wrapper.swiglu_limit,
                )
            lengths = torch.zeros(e, device=x.device, dtype=torch.int32)
            lengths.scatter_add_(0, ids.flatten().long(), torch.ones_like(ids).flatten())
            low = lengths[ids.long()] < RIDGE[fmt]
            # Valid global ID in the second (nonlocal) expert range; not an
            # invalid index or a zero-weight multiplication on a local expert.
            for label, excluded in (("low", ~low), ("high", low)):
                if bool(excluded.all()):
                    continue
                selected = torch.where(excluded, ids + e, ids)
                if (key, label) not in self.warm:
                    live(self.wrappers[key], x, sf, selected, scores, *args, **kwargs)
                    self.warm.add((key, label))
                self.condition = (fmt, label)
                live(self.wrappers[key], x, sf, selected, scores, *args, **kwargs)
                self.condition = None
            self.condition = (fmt, "joint")
            y = live(wrapper, x, sf, ids, scores, *args, **kwargs)
            self.condition = None
            return y

        self.hooks.enter_context(patch.object(CuteDslMoEWrapper, "run", run))
        permute = fp8._ranked_permute
        original = fp8._gluon_sm10x_2cta_fp8

        @wraps(permute)
        def route(x, ids, ranks, counts, bm, *args, **kwargs):
            assert bm == 256
            self.counts = counts
            return permute(x, ids, ranks, counts, bm, *args, **kwargs)

        @wraps(original)
        def grouped(a, experts, used, h, y, *weights):
            ntiles = int(used.item()) // 256
            eids = experts[:ntiles]
            low = self.counts[eids.long()] < RIDGE["fp8"]
            for label, keep in (("low", low), ("high", ~low)):
                idx = keep.nonzero().flatten()
                if not len(idx):
                    continue
                size = len(idx) * 256
                x = a.view(torch.uint8).reshape(-1, 256, 512).index_select(0, idx)
                x = x.view(a.dtype).reshape(-1, 512)
                args = (
                    x,
                    eids.index_select(0, idx),
                    torch.full_like(used, size),
                    h[:size],
                    torch.empty_like(y[:size]),
                    *weights,
                )
                if ("fp8", label) not in self.warm:
                    original(*args)
                    self.warm.add(("fp8", label))
                self.condition = ("fp8", label)
                self.timed(original, *args)
                self.condition = None
                del x, args
            self.condition = ("fp8", "joint")
            out = self.timed(original, a, experts, used, h, y, *weights)
            self.condition = None
            return out

        self.hooks.enter_context(patch.object(fp8, "_ranked_permute", route))
        self.hooks.enter_context(patch.object(fp8, "_gluon_sm10x_2cta_fp8", grouped))
        return self

    def __exit__(self, exc_type, exc, tb):
        self.hooks.close()
        if exc_type:
            return False
        elapsed, calls = Counter(), Counter()
        for layer, fmt, label, a, b in self.events:
            elapsed[layer, fmt, label] += a.elapsed_time(b)
            calls[layer, fmt, label] += 1
        rows = []
        for layer, fmt in sorted({(l, f) for l, f, _ in elapsed}):
            row = {"layer": layer, "format": fmt}
            for label in ("low", "high", "joint"):
                row[label] = elapsed[layer, fmt, label]
                row[label + "_calls"] = calls[layer, fmt, label]
            rows.append(row)
        assert {r["layer"] for r in rows} == set(range(2, 38))
        save(self.trace.root / f"replay-{self.trace.i}-r{self.trace.rank}.json", rows)
        return False
