"""Per-rank CUDA event timelines. No profiler or route histogram in throughput rows."""

import gzip
import json
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps

import numpy as np
import torch

from check_env import save


class Timeline:
    profile_step = 4  # zero based, after the D3 prefix

    def __init__(self, folder, rank, diagnostic=False):
        self.root = folder
        self.rank = rank
        self.diagnostic = diagnostic
        self.stable = self.replay = False
        self.steps = []
        self.stages = Counter()
        self.layout = None
        self.i = -1
        self.active = False
        self.events = []
        self.category = "other"
        self.tiles = Counter()
        self.layers = {}
        self.captures = {}
        self.profile_error = None
        self.native_calls = []
        self.kv_modes = []

    def stamp(self, category):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((self.category, event))
        self.category = category
        return event

    @contextmanager
    def period(self, key):
        prev = self.category
        self.stamp(key)
        try:
            yield
        finally:
            self.stamp(prev)

    def kernel_log(self, profiler):
        # Do not export process metadata, CPU stacks or Python paths.
        kernels = []
        names = {}
        for e in profiler.events():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            name = e.name
            idx = names.setdefault(name, len(names))
            kernels.append(
                [
                    idx,
                    e.device_index,
                    e.device_resource_id,
                    round(e.time_range.start, 3),
                    round(e.time_range.elapsed_us(), 3),
                ]
            )
        if not kernels:
            raise RuntimeError("no CUPTI CUDA events")
        data = {
            "step": self.profile_step,
            "names": list(names),
            "columns": ["name", "device", "stream", "start_us", "duration_us"],
            "kernels": kernels,
        }
        with gzip.open(self.root / "kernels.json.gz", "wt") as f:
            json.dump(data, f, separators=(",", ":"))

    @contextmanager
    def step(self, i):
        self.i = i
        self.full = self.cached = self.calls = self.exchanges = self.ulysses = 0
        self.tiles.clear()
        self.events.clear()
        self.category = "other"
        self.layer_events = []
        self.backend_events = []
        self.is_capture = self.diagnostic and i in (1, self.profile_step)
        profiling = self.diagnostic and not self.replay and i == self.profile_step and self.rank == 0
        prof = nullcontext()
        replay = nullcontext()
        if self.replay and self.is_capture:
            from replay import Replay

            replay = Replay(self)
        if profiling:
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
        torch.cuda.synchronize()
        with prof as p, replay:
            self.active = True
            t0 = time.perf_counter()
            start = self.stamp("other")
            try:
                yield
            finally:
                self.active = False
            end = self.stamp("other")
            end.synchronize()
            host_ms = (time.perf_counter() - t0) * 1000
        if profiling:
            try:
                self.kernel_log(p)
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
                self.profile_error = type(exc).__name__ + ": " + str(exc)[:180]
                print("PROFILER_ERROR", self.profile_error, flush=True)
        cuda_ms = start.elapsed_time(end)
        exclusive = Counter()
        for (_, a), (key, b) in zip(self.events, self.events[1:]):
            exclusive[key] += a.elapsed_time(b)
        # Under HBM pressure S5 can decline the asymmetric KV cache and
        # approximate all middle blocks. Count that explicitly, not as MoE.
        skipped = i in (8, 10, 11, 13, 14) and (self.full, self.cached, self.calls) == (4, 0, 0)
        if not skipped and (self.calls != 36 or self.full + self.cached != 40):
            raise RuntimeError(
                f"unexpected step {i}: routes={self.calls}, attention={self.full}+{self.cached}"
            )
        layers = [a.elapsed_time(b) for a, b in self.layer_events]
        slices = [[name, a.elapsed_time(b)] for name, a, b in self.backend_events]
        self.steps.append(
            {
                "step": i,
                "host_ms": host_ms,
                "cuda_ms": cuda_ms,
                "ms": dict(exclusive),
                "closure_pct": 100 * abs(sum(exclusive.values()) - host_ms) / host_ms,
                "full": self.full,
                "cached": self.cached,
                "local_expert_calls": self.calls,
                "ep_a2a": self.exchanges,
                "ulysses_a2a": self.ulysses,
                "tiles": dict(self.tiles),
                "routed_layer_ms": layers,
                "mixed_subcalls": slices,
            }
        )
        if self.is_capture:
            self.save_counts()

    def histogram(self, module, tokens, ids):
        """Rank-local IDs include head offsets for NVFP4, not for grouped FP8."""
        layer = self.layers[id(module)]
        size, video = self.layout.valid, self.layout.video
        if ids.ndim == 2:
            all_ids = ids.view(-1, 4, 8).transpose(0, 1)
            offsets = torch.arange(4, device=ids.device, dtype=ids.dtype)[:, None, None] * 256
            all_ids = all_ids - offsets
        else:
            all_ids = ids
        assert all_ids.shape == (4, size + self.layout.pad, 8)

        def count(x):
            x = x.reshape(4, -1)
            return torch.zeros(4, 256, dtype=torch.int32, device=x.device).scatter_add_(
                1, x.long(), torch.ones_like(x, dtype=torch.int32)
            )

        assert layer not in self.captures
        self.captures[layer] = (
            count(all_ids[:, :video]),
            count(all_ids[:, video:size]),
            count(all_ids[:, size:]),
            torch.linalg.vector_norm(tokens[: video * 4].flatten(), ord=float("inf")),
        )

    def save_counts(self):
        if sorted(self.captures) != list(range(2, 38)):
            raise ValueError(f"Missing MoE layers: {sorted(self.captures)}")
        arrays = [torch.stack(xs).float().cpu().numpy() for xs in zip(*self.captures.values())]
        v, nv, pad = [x.astype(np.int32) for x in arrays[:3]]
        for x, n in zip(
            (v, nv, pad), (self.layout.video, self.layout.valid - self.layout.video, self.layout.pad)
        ):
            assert x.shape == (36, 4, 256) and np.all(x.sum(axis=-1) == n * 8)
        np.savez_compressed(
            self.root / f"counts-{self.i}-r{self.rank}.npz",
            layers=list(self.captures),
            video=v,
            nonvideo=nv,
            pad=pad,
            video_amax=arrays[3],
        )
        self.captures.clear()

    @contextmanager
    def install(self, transformer):
        from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
            Magi2BlackwellFp4Experts,
        )
        from sglang.multimodal_gen.runtime.cache.magi2_cache import (
            _Magi2AsymCacheController,
        )
        from sglang.multimodal_gen.runtime.layers.attention.parallel import usp
        from sglang.multimodal_gen.runtime.models.dits import magi2_base as base
        from sglang.multimodal_gen.runtime.models.dits import magi2_moe as moe
        from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
            PipelineStage,
        )

        for b in transformer.blocks:
            if isinstance(b.mlp, base._MoE):
                experts = b.mlp.moe_mlp.experts
                self.layers[id(experts)] = b.layer_idx
                if experts._blackwell_fp4 is not None:
                    self.layers[id(experts._blackwell_fp4)] = b.layer_idx
        restored = []

        def replace(cls, name, fn):
            orig = getattr(cls, name)
            restored.append((cls, name, orig))
            setattr(cls, name, wraps(orig)(fn))

        def instrument(cls, name, key):
            fn = getattr(cls, name)

            def call(*args, **kw):
                if not self.active:
                    return fn(*args, **kw)
                category = key
                if category == "gather":
                    category = (
                        "ulysses"
                        if self.category == "attention"
                        else "ep"
                        if self.category == "moe_aux"
                        else "other"
                    )
                if key == "ulysses":
                    self.ulysses += 1
                if key == "ep":
                    self.exchanges += 1
                if key == "routed":
                    self.calls += 1
                    if self.is_capture:
                        with self.period("histogram"):
                            self.histogram(*args[:3])
                prev = self.category
                a = self.stamp(category)
                result = fn(*args, **kw)
                b = self.stamp(prev)
                if key == "routed":
                    self.layer_events.append((a, b))
                return result

            replace(cls, name, call)

        def stage_call(stage, batch, args):
            t = time.perf_counter()
            result = original_stage(stage, batch, args)
            self.stages[type(stage).__name__] += time.perf_counter() - t
            return result

        def record_dit(model, x, *args, **kw):
            self.native_calls.append(len(x))
            return original_dit(model, x, *args, **kw)

        def record_mode(ctrl, *args, **kw):
            result = original_mode(ctrl, *args, **kw)
            self.kv_modes.append(result)
            return result

        def exchange(send, group, beside):
            # Attribute the overlapped compute to the compute branch; count only
            # the exposed part of the dispatch/combine window in communication.
            def compute():
                with self.period("moe_aux"):
                    return beside()

            if not self.active:
                return original_exchange(send, group, beside)
            self.exchanges += 1
            with self.period("ep"):
                return original_exchange(send, group, compute)

        original_stage = PipelineStage.__call__
        original_dit = base.Magi2BaseDiT.forward
        original_mode = _Magi2AsymCacheController.resolve_kv_storage_mode
        original_exchange = moe._nccl_exchange_beside
        try:
            replace(PipelineStage, "__call__", stage_call)
            replace(base.Magi2BaseDiT, "forward", record_dit)
            replace(_Magi2AsymCacheController, "resolve_kv_storage_mode", record_mode)
            replace(moe, "_nccl_exchange_beside", exchange)
            for module, key, methods in (
                (base._Attention, "attention", ("forward", "forward_nonvideo_cached_kv")),
                (base._MoE, "moe_aux", ("_forward_parts", "forward_replicated_nonvideo")),
                (moe.Magi2MultiHeadRouter, "router", ("route_ranked", "route_base_ranked", "forward")),
                (moe.Magi2MultiHeadExperts, "routed", ("forward_grouped_base",)),
                (Magi2BlackwellFp4Experts, "routed", ("forward",)),
                (usp, "ulysses", ("_usp_all_to_all_single",)),
                (moe.Magi2MultiHeadMoE, "ep", ("_gather_owned_heads", "_scatter_owned_heads")),
                (torch.distributed, "gather", ("all_gather_into_tensor",)),
            ):
                for name in methods:
                    instrument(module, name, key)
            yield
        finally:
            for cls, name, orig in reversed(restored):
                setattr(cls, name, orig)

    def export(self, stats):
        save(
            self.root / f"rank{self.rank}.json",
            {
                "stages_s": self.stages,
                "steps": self.steps,
                "sol": stats,
                "kv": self.kv_modes,
                "tokens_per_forward": self.native_calls,
                "layout": self.layout.metadata() if self.layout else None,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "profile_error": self.profile_error,
            },
        )
