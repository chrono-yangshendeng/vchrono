"""MAGI-2 Base, U4=EP4, T2VA. Patch only this worker, never the engine checkout.

The DiT sees [V0..Vb | A0..Ab | T0..Tb | SP padding]. This preserves its
video prefix, modality linears, expert precision and asymmetric cache. Only
attention sees [V0 A0 T0 | ... | Vb Ab Tb]. RoPE restarts at each request.
"""

from contextlib import contextmanager
from itertools import accumulate

import torch
import torch.nn.functional as F


class Layout:
    def __init__(self, sizes, device, sp=4):
        assert sizes and all(len(x) == 3 and min(x) > 0 for x in sizes)
        self.sizes = tuple(sizes)
        self.lengths = tuple(map(sum, sizes))
        self.offsets = tuple(accumulate(self.lengths, initial=0))
        self.valid = sum(self.lengths)
        self.pad = -self.valid % sp
        self.cu = torch.tensor(self.offsets, device=device, dtype=torch.int32)
        self.video, self.audio, self.text = map(sum, zip(*sizes))
        self.spans = [[] for _ in sizes]
        start = 0
        for modality in range(3):
            for i, size in enumerate(sizes):
                stop = start + size[modality]
                self.spans[i].append(slice(start, stop))
                start = stop
        self.ids = torch.cat(
            [
                torch.full((n,), i, dtype=torch.long, device=device)
                for i, n in enumerate((self.video, self.audio, self.text + self.pad))
            ]
        )
        self.rows = tuple(
            torch.cat([torch.arange(s.start, s.stop, device=device) for s in spans])
            for spans in self.spans
        )
        self.perm = torch.cat(self.rows)
        self.nv = tuple(r[nv:] - self.video for r, (nv, _, _) in zip(self.rows, sizes))
        self.single = len(sizes) == 1
        self.local_ids = [self.ids.index_select(0, r) for r in self.rows]
        assert start == self.valid

    def metadata(self):
        return {
            "vat": self.sizes,
            "cu_seqlens": self.offsets,
            "sp_pad": self.pad,
            "attn_pairs": sum(n * n for n in self.lengths),
            "unmasked_pairs": self.valid**2,
            "cfg": False,
            "dit_batch": len(self.sizes),
        }

    def dense(self, attn, q, k, v, sink):
        from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
        from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
            apply_attention_sink_and_pad,
        )

        def pack(x):
            return x[0, : self.valid] if self.single else x[0].index_select(0, self.perm)

        z, lse = flash_attn_varlen_func(
            pack(q),
            pack(k),
            pack(v),
            self.cu,
            self.cu,
            max_seqlen_q=max(self.lengths),
            max_seqlen_k=max(self.lengths),
            softmax_scale=attn.dim**-0.5,
            causal=False,
            num_splits=1,
            return_softmax_lse=True,
            ver=4,
        )
        # The sink is a learned per-head logit, not another request or a KV row.
        if lse.shape == (self.valid, q.shape[2]):
            lse = lse.T
        z = apply_attention_sink_and_pad(z[None], lse[None], sink, self.valid)
        if self.single and not self.pad:
            return z
        return torch.zeros_like(q, memory_format=torch.contiguous_format).index_copy_(1, self.perm, z)

    def sparse(self, attn, q, k, v, sink, attend):
        # Sol's mask, block statistics, K means and fallbacks must all be local.
        result = torch.zeros_like(q, memory_format=torch.contiguous_format)
        for rows, ids, (nv, _, _) in zip(self.rows, self.local_ids, self.sizes):
            values = attend(
                attn,
                *(t.index_select(1, rows) for t in (q, k, v)),
                len(rows),
                sink,
                sol_modality_valid=ids,
                sol_force_mask_cache={},
                video_prefix_len=nv,
                has_nonvideo=True,
            )
            result.index_copy_(1, rows, values)
        return result

    def cached(self, attn, q, kv, vv, kn, vn, sink, attend):
        # S5 middle blocks replay only audio/text against post-RoPE video KV.
        assert q.shape[1] == kn.shape[1] == vn.shape[1] == self.valid - self.video
        assert kv.shape[1] == vv.shape[1] == self.video
        result = torch.empty_like(q, memory_format=torch.contiguous_format)
        for (vid, _, _), rows in zip(self.spans, self.nv):
            values = attend(
                attn,
                q.index_select(1, rows),
                kv[:, vid],
                vv[:, vid],
                kn.index_select(1, rows),
                vn.index_select(1, rows),
                sink,
            )
            result.index_copy_(1, rows, values)
        return result


def _head_views(experts):
    """Disjoint weight views, not four copies. Never partition along users."""
    from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
        Magi2BlackwellFp4Experts,
    )

    if not hasattr(experts, "_track_heads"):
        h, e = experts.num_heads, experts.num_experts_per_head
        assert (h, e) == (4, 256)
        heads = []
        for i in range(h):
            weights = tuple(
                w.chunk(h, 0)[i]
                for w in (
                    experts.w1_q,
                    experts.w1_sf_swizzled,
                    experts.w1_scale_2,
                    experts.w2_q,
                    experts.w2_sf_swizzled,
                    experts.w2_scale_2,
                )
            )
            assert all(w.is_contiguous() for w in weights)
            heads.append(
                Magi2BlackwellFp4Experts(
                    num_heads=1,
                    num_experts_per_head=e,
                    head_dim=experts.head_dim,
                    intermediate_size=experts.intermediate_size,
                    packed=weights,
                    w4a16_early_steps=experts.w4a16_early_steps,
                )
            )
        experts._track_heads = tuple(heads)
    return experts._track_heads


def _fixed_w4a4(layer, x, ids, weights, multiplier):
    """Fixed global x scale, still dynamic per-16 E4M3 scales & 4/6 MSE.

    Upstream _run_chunk normalizes by ||x||_inf over *all* rows, coupling
    requests even with perfect attention masks. 64 gives range +/-42;
    the stable control uses 8 (range +/-336) for additional outlier headroom.
    """
    from flashinfer import SfLayout, nvfp4_quantize
    from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
        _get_cutedsl_moe_wrapper,
        _w4a4_tactic,
    )

    sf1, sf2 = layer._mma_scale_views()
    wrapper = _get_cutedsl_moe_wrapper(
        x.device.index,
        layer.num_local_experts,
        ids.shape[1],
        layer.head_dim,
        layer.intermediate_size,
        "w4a4",
        layer.swiglu_alpha,
        layer.swiglu_beta,
        layer.swiglu_limit,
    )
    if getattr(layer, "_track_mult", None) != multiplier:
        layer._track_mult = multiplier
        layer._track_scale = torch.full((1,), multiplier, device=x.device, dtype=torch.float32)
        layer._track_alpha = layer.w1_scale_2 / multiplier
    xq, sf = nvfp4_quantize(
        x,
        layer._track_scale,
        sfLayout=SfLayout.layout_linear,
        backend="cute-dsl",
        nvfp4_4over6=layer._act_4over6_recipe,
    )
    args = [
        xq,
        sf.unsqueeze(-1),
        ids,
        weights,
        layer.w1_q,
        sf1,
        layer._track_alpha,
        layer.fc2_input_scale,
        layer.w2_q,
        sf2,
        layer.w2_alpha,
    ]
    return wrapper.run(*args, tactic=_w4a4_tactic(wrapper, args), nvfp4_4over6=None)


def fp4_shared(experts, x, ids, weights, w4a16, trace):
    """Keep one route/exchange for all users; bound FlashInfer's int32 unpermute.

    When a single head exceeds 480k rows interleave stripes across the entire
    packed sequence. Report repeated tiles rather than claiming one HBM read.
    """
    if w4a16 and len(x) <= 32000:
        trace.tiles["w4a16_tail"] += 1
        return experts._run_chunk(x, ids, weights, w4a16=True)
    out = torch.empty_like(x)
    heads = experts.num_heads
    limit = min(experts._DET_MAX_ROWS, (2**31 - 1) // (experts.head_dim * ids.shape[1]))
    stripes = (len(x) // heads + limit - 1) // limit
    for head, mod in enumerate(_head_views(experts)):
        for stripe in range(stripes):
            sl = slice(head + stripe * heads, None, heads * stripes)
            local_ids = ids[sl].contiguous() - head * experts.num_experts_per_head
            tokens = x[sl].contiguous()
            prob = weights[sl].contiguous()
            assert len(tokens) <= limit
            if w4a16:
                y = mod._run_chunk(tokens, local_ids, prob, w4a16=True)
            else:
                y = _fixed_w4a4(mod, tokens, local_ids, prob, 8.0 if trace.stable else 64.0)
            out[sl] = y
            trace.tiles["w4a16" if w4a16 else "w4a4"] += 1
            del tokens, local_ids, prob, y
    return out


@contextmanager
def isolated(layout, trace, sol):
    from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
        Magi2BlackwellFp4Experts,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_base import _Attention

    attend = _Attention._attend_group
    cached = _Attention._attend_nv_with_cached_video_kv
    original = Magi2BlackwellFp4Experts._run

    def separated(self, q, k, v, valid, sink, **kwargs):
        assert not kwargs.get("force_dense_video_ranges")
        assert q.shape[1] == layout.valid + layout.pad and valid == layout.valid
        trace.full += 1
        if sol and trace.i >= 3:
            return layout.sparse(self, q, k, v, sink, attend)
        return layout.dense(self, q, k, v, sink)

    def replay(self, q, kv, vv, kn, vn, sink):
        trace.cached += 1
        return layout.cached(self, q, kv, vv, kn, vn, sink, cached)

    def shared(self, x, ids, weights, *, w4a16):
        start = trace.stamp("routed")
        result = fp4_shared(self, x, ids, weights, w4a16, trace)
        mode = "tail" if w4a16 and len(x) <= 32000 else "early" if w4a16 else "video"
        trace.backend_events.append((mode, start, trace.stamp("routed")))
        return result

    _Attention._attend_group = separated
    _Attention._attend_nv_with_cached_video_kv = replay
    Magi2BlackwellFp4Experts._run = shared
    try:
        yield
    finally:
        _Attention._attend_group = attend
        _Attention._attend_nv_with_cached_video_kv = cached
        Magi2BlackwellFp4Experts._run = original


def denoise(stage, requests, transformer, trace, sol):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
        base_denoising as sd,
    )

    first = requests[0]
    device, steps = first.latents.device, len(first.timesteps)
    sizes, coords, prompts = [], [], []
    for req in requests:
        if (
            req.do_classifier_free_guidance
            or getattr(req, "rollout", False)
            or req.extra.get("magi2_groups")
            or any(
                v is not None and not (isinstance(v, (tuple, list, dict)) and len(v) == 0)
                for v in req.extra.get("magi2_conditions", {}).values()
            )
        ):
            raise ValueError("Only independent T2VA requests without CFG or references")
        for field in ("fps", "num_frames", "width", "height", "num_inference_steps"):
            assert getattr(req, field) == getattr(first, field)
        assert torch.equal(req.timesteps, first.timesteps)
        assert torch.equal(req.paired_timesteps, first.paired_timesteps)
        assert req.sampling_params.cache_dit_params == first.sampling_params.cache_dit_params
        assert req.sampling_params.enable_cache_dit == first.sampling_params.enable_cache_dit
        assert req.sampling_params.quality == first.sampling_params.quality == "high"
        grid = tuple(req.latents.shape[1:])
        text = req.prompt_embeds[0]
        a = len(req.audio_latents)
        sizes.append((req.latents[0].numel(), a, len(text)))
        coords.append(sd._coordinates(grid, a, len(text), 0, device, fps=req.fps))
        prompts.append(text)

    assert transformer.size == 4
    layout = Layout(sizes, device)
    trace.layout = layout
    text = F.pad(torch.cat(prompts), (0, 0, 0, layout.pad))
    positions = F.pad(
        torch.cat([torch.cat([c.split(size)[j] for size, c in zip(sizes, coords)]) for j in range(3)]),
        (0, 0, 0, layout.pad),
        value=1,
    )
    if layout.pad:
        positions[-layout.pad :, 1:4] = 0
    stage._maybe_enable_cache_dit(steps, first)
    stage._maybe_toggle_quality_fusions(first)
    first.extra["_magi2_has_video_ref"] = False
    times = torch.stack(
        (first.timesteps, first.paired_timesteps, torch.zeros_like(first.timesteps)), dim=1
    )
    features = sd.sinusoidal_embedding_1d(transformer.config.time_channel_dim, times.to(device) * 1000.0)
    x = first.latents.new_zeros((len(layout.ids), first.audio_latents.shape[1]))
    dts = [req.scheduler.precompute_dts(device) for req in requests]
    channels = first.latents.shape[0]
    try:
        plan = transformer.prepare_step_plan(
            text, positions, layout.ids, layout.valid, force_dense_video_ranges=()
        )
        assert plan.meta.video_prefix_len == layout.video and not plan.meta.global_unsorted
        with isolated(layout, trace, sol):
            for i in range(steps):
                stage.check_cancelled(requests)
                with (
                    trace.step(i),
                    sd.set_forward_context(
                        current_timestep=i,
                        attn_metadata=None,
                        forward_batch=first,
                        quality="high",
                    ),
                ):
                    for req, (vs, aa, _) in zip(requests, layout.spans):
                        x[vs, :channels] = req.latents.flatten(1).T
                        x[aa] = req.audio_latents
                    t = features[i].index_select(0, layout.ids)
                    t[layout.valid :] = 0
                    velocity = transformer(x, time_features=t, step_plan=plan)
                    for req, (vs, aa, _), (dtv, dta) in zip(requests, layout.spans, dts):
                        req.latents, req.audio_latents = req.scheduler.step(
                            i,
                            req.latents,
                            req.audio_latents,
                            velocity[vs, :channels].T.reshape_as(req.latents),
                            velocity[aa],
                            dt_v=dtv[i],
                            dt_a=dta[i],
                        )
                    del t, velocity
                if trace.diagnostic and i == trace.profile_step:
                    # This pass is a real prefix of the 16-step trajectory, never an E2E row.
                    break
    finally:
        sd._release_denoising_workspaces(transformer)
    return first
