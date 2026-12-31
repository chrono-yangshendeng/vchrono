"""One process per rank. Warmup, measurement and media publication are disjoint."""

import os
import sysconfig
from collections import Counter
from contextlib import contextmanager
from functools import wraps

import torch
import torch.distributed as dist

from measure import (
    CONFIG,
    OUT,
    RUN,
    WORK,
    Timings,
    clock,
    event,
    mux,
    profile_for,
    prompt,
    record,
    save,
    sha,
    versions,
)

GROUP = os.environ["B1_GROUP"]
PROFILE = profile_for(GROUP)
RANK = int(os.environ["LOCAL_RANK"])
N = PROFILE["n"]
DEVICE = torch.device("cuda", RANK)
STAGES = Timings()
COUNTS = Counter()
FACTS = {}
TRAJECTORY = []
WARM = {"id": "warm", "seconds": 2, "seed": 11, "steps": 2, "size": 720, "fps": 25}


def text(j):
    return (
        "A bicycle mechanic turns a front wheel. Soft chain ticks."
        if j is WARM
        else prompt(j)
    )


def count(owner, name, key):
    original = getattr(owner, name)

    @wraps(original)
    def wrapped(*a, **kw):
        COUNTS[key] += 1
        return original(*a, **kw)

    setattr(owner, name, wrapped)


def observe_rba(pipeline):
    import inference.pipeline.pipeline as base
    from inference import backends
    from inference.pipeline.data_proxy import Sequence

    for method, key in [
        ("_encode_conditions", "encode_s"),
        ("_decode_video", "video_decode_s"),
        ("_decode_audio", "audio_decode_s"),
    ]:
        STAGES.bind(pipeline, method, key)
    original = Sequence.forward

    def step(seq, *args, **kw):
        idx = COUNTS["steps"]
        COUNTS["steps"] += 1
        if idx == 0:
            FACTS.update(
                V=seq.V, A=seq.A, valid=seq.valid, padded=seq.total, rows=seq.total // N
            )
        with STAGES.measure(f"step_{idx:02d}_s"):
            result = original(seq, *args, **kw)
        if RANK == 0 and FACTS.get("keep_steps"):
            # Retain velocity tensors only for explicit paired audits.
            # Hash after the timer, not with a per-step host synchronization.
            TRAJECTORY.append(result)
        return result

    Sequence.forward = step
    if PROFILE["port"] == "hopper":
        from inference.backends.hopper import magi2 as h
        from inference.backends.hopper import pipeline as hp

        STAGES.bind(hp, "denoise", "denoise_s")
        count(h, "flash_attn_func", "hopper_FA_fallback")
        count(h, "_run_sdpa_with_sinks_chunked", "hopper_chunked_sdpa")
        count(h, "grouped_moe_fp8_forward", "hopper_grouped_moe_fp8")
        return

    from magi_sparse import protect
    from magi_sparse.protect import neon_long
    from rba_magi2.kernels import (
        ap_gatedirect,
        ap_router,
        attnopt,
        mhc9_exact,
        neon,
        neon_shared,
    )
    from rba_magi2.kernels.attn_fa4_rebalance_v5 import FA4RebalancerV5

    STAGES.bind(base, "denoise", "denoise_s")
    STAGES.bind(backends, "denoise", "denoise_s")
    if hasattr(neon_long, "tiled_experts"):
        count(neon_long, "tiled_experts", "tiled_experts")
    for owner, name, key in [
        (dist, "all_to_all_single", "EP_all_to_all"),
        (attnopt, "_get_split_qkv_weights", "split_qkv"),
        (ap_router, "scores", "ap_router"),
        (ap_gatedirect, "gated", "ap_gatedirect"),
        (neon, "_bucket_and_gather", "neon_bucket"),
        (mhc9_exact, "sink", "mhc9_sink"),
        (mhc9_exact, "addpost", "mhc9_addpost"),
        (neon_shared, "project", "neon_short_project"),
        (neon_long.OptIn, "run", "long_neon"),
        (neon_long, "gate_up_tma_gather", "quack_tma_gather"),
    ]:
        count(owner, name, key)

    original_split = FA4RebalancerV5.run_fa4_split

    def split(self, *a, **kw):
        COUNTS["v5_calls"] += 1
        result = original_split(self, *a, **kw)
        if result[-1]:
            COUNTS["donated_rows"] += result[-1]
        FACTS["v5_calibration"] = self.calib_history
        return result

    FA4RebalancerV5.run_fa4_split = split
    original_scope = protect.s8_scope

    @contextmanager
    def scope(owner, seq, plan, stats, mode, spec, **kw):
        with original_scope(owner, seq, plan, stats, mode, spec, **kw) as sparse:
            yield sparse
        FACTS.update(cache=dict(stats), sparse=dict(sparse), resolved=mode)

    protect.s8_scope = scope


def wide_check():
    """Test the experimental selector's >2048 block case against ordering and mass invariants."""
    from magi_sparse.protect.runtime_kkt import choose

    gen = torch.Generator(device=DEVICE).manual_seed(42)
    for k in (1771, 2671):
        x = torch.randn((64, 2, k), generator=gen, device=DEVICE)
        nk = k + 9
        counts, idx, mask = choose(x, x.new_zeros(8, k), nk, 0.24)
        selected = idx[0][torch.arange(nk, device=DEVICE) < counts[0, :, :, None]]
        assert int(counts.sum()) == round(nk * 0.24) * 128
        assert int(selected.min()) >= 0 and int(selected.max()) < nk
        assert torch.equal(counts[0].long(), mask.sum(-1) + nk - k)
        for row, size, keep in zip(
            idx[0].flatten(0, 1), counts.flatten(), mask.flatten(0, 1)
        ):
            assert torch.equal(
                row[:size].long(),
                torch.cat(
                    [torch.nonzero(keep).flatten(), torch.arange(k, nk, device=DEVICE)]
                ),
            )


@torch.no_grad()
def stage_experts(model, banks):
    """Optional paired capacity control, not a stock or resident measurement.

    The same BF16 gate/up and down tensors are moved for both variants.
    Share just one device slot. Keep the source pageable: registering 432
    GiB of pinned allocations failed on this host. Each layer invocation,
    including compact audio/text passes, refreshes the slot before compute.
    """
    from inference.model.magi2 import MoELayer

    modules = [m for m in model.modules() if isinstance(m, MoELayer)]
    assert len(modules) == 36 and 0 < banks <= len(modules)
    buffers = None
    for i in range(banks):
        mod = modules[i * len(modules) // banks]
        pair = (mod.moe_mlp.W_gate_up, mod.moe_mlp.W_down)
        if buffers is None:
            buffers = [torch.empty_like(t) for t in pair]
        cpu = []
        for weight, slot in zip(pair, buffers, strict=True):
            assert weight.shape == slot.shape and weight.dtype == torch.bfloat16
            cpu.append(weight.detach().cpu())
            weight.data = slot

        def restore(module, args, source=cpu, target=buffers):
            for dst, src in zip(target, source, strict=True):
                dst.copy_(src, non_blocking=True)
            COUNTS["expert_stages"] += 1

        mod.register_forward_pre_hook(restore)
    torch.cuda.empty_cache()


def load_rba():
    import importlib.util
    from types import SimpleNamespace

    import inference.pipeline.pipeline as base
    from inference.backends import BackendOptions, build_pipeline
    from inference.common.magi2_config import load_config
    from inference.infra import parallel
    from inference.pipeline.pipeline import Request
    from magi_sparse.protect import resolve_mode

    dev = parallel.init_distributed()
    assert dev == DEVICE and parallel.world_size() == N
    cap = torch.cuda.get_device_capability(dev)
    assert cap == (10, 0)
    if PROFILE["port"].startswith("sm100-wide"):
        wide_check()
    if PROFILE["port"] == "hopper" and RANK == 0:
        try:
            import rba_magi2

            rba_magi2.install("stack9")
        except RuntimeError as exc:
            event("4rank_stack9_rejected", GROUP, reason=str(exc))
        else:
            raise AssertionError("Expected world size guard")
    if RANK == 0:
        # Check upstream guard on this machine without loading a 4-rank BF16 model.
        for v in (115200, 226800, 342000):
            seq = SimpleNamespace(
                grid=(v // 3600, 45, 80), V=v, A=200, total=v + 800, valid=v + 798
            )
            try:
                res = resolve_mode("protect", seq, 25, 16, "stack9", N, cap)
            except ValueError as exc:
                res = str(exc)
            event(
                "selector",
                GROUP,
                V=v,
                mode=res,
                auto=resolve_mode("auto", seq, 25, 16, "stack9", N, cap),
            )
    cfg = load_config(str(WORK / PROFILE["port"] / "configs/magi2.json"))
    opts = BackendOptions(**PROFILE["options"])
    stream = PROFILE["port"] != "hopper" and os.getenv("B1_NATIVE") != "1"
    if stream:
        # Stock PeerWeights.restore materializes the entire encoder on rank 0
        # before encoding. Reuse RBA's BF16 layer-streaming Qwen implementation
        # without importing the Hopper-specific transformer or changing the DiT.
        spec = importlib.util.spec_from_file_location(
            "stream_te", WORK / "upstream/inference/backends/hopper/text_encoder.py"
        )
        encoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(encoder)
        base.JointTextEncoder = encoder.JointTextEncoder
        base.PeerWeights = lambda *args: None
        if RANK == 0:
            event(
                "encoder", GROUP, strategy="Hopper BF16 layer streaming; no peer copy"
            )
    pipe = build_pipeline(cfg, dev, opts)
    if banks := PROFILE.get("stage_experts", 0):
        stage_experts(pipe.model, banks)
    observe_rba(pipe)

    def generate(j):
        FACTS["port"] = PROFILE["port"]
        if banks:
            FACTS["staging"] = {"banks": banks, "source": "pageable", "slots": 1}
        FACTS["keep_steps"] = GROUP in ("D", "V", "StockD", "StockV") and (
            j["seconds"] == 5 or "prime_of" in j or j.get("velocity_audit", False)
        )
        peer = getattr(pipe, "peer_weights", None)
        FACTS["streaming_te"] = stream or PROFILE["port"] == "hopper"
        FACTS["peer_weights"] = len(peer.entries) if peer else 0
        pipe.ec.num_inference_steps = j["steps"]
        if hasattr(pipe, "_b300_opts"):
            pipe._b300_opts = (
                BackendOptions(
                    kernel_backend="b300",
                    b300_step_cache="dense",
                    sparse_mode="off",
                    b300_fa4_rebalance="off",
                )
                if j is WARM
                else opts
            )
        request = Request(
            prompt=text(j),
            seconds=j["seconds"],
            resolution=f"{j['size']}p",
            fps=j["fps"],
            seed=j["seed"],
            enhance_prompt=False,
        )
        result = pipe.generate(request)
        if banks:
            assert COUNTS["expert_stages"] == banks * j["steps"]
        return result

    return generate


def serve(generate, jobs):
    if RANK == 0:
        event("loaded", GROUP)
    for job in [WARM, *jobs]:
        COUNTS.clear()
        FACTS.clear()
        TRAJECTORY.clear()
        torch.cuda.synchronize()
        dist.barrier(device_ids=[RANK])
        torch.cuda.reset_peak_memory_stats()
        if RANK == 0:
            event("warming" if job is WARM else "timing", job["id"])
        start = clock()
        result = generate(job)
        torch.cuda.synchronize()
        generated = clock()
        if RANK == 0 and job is not WARM:
            video, audio = result
            path = WORK / "tmp" / (job["id"] + ".mp4")
            mux(video, audio, job, path)
            end = clock()
        stages = STAGES.report()
        gpu = dict(
            alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            calls=dict(COUNTS),
            stages=stages,
            **FACTS,
        )
        ranks = [None] * N
        dist.all_gather_object(ranks, gpu)
        if RANK == 0:
            if job is WARM:
                event("warmed", GROUP, elapsed=generated - start, request=WARM)
            else:
                evidence = {
                    "ranks": ranks,
                    "rgb_sha256": sha(video.tobytes()),
                    "pcm_sha256": sha(audio.tobytes()),
                    "velocity_hashes": [
                        [
                            sha(t.detach().contiguous().cpu().numpy().tobytes())
                            for t in pair
                        ]
                        for pair in TRAJECTORY
                    ],
                }
                stages.update(pipeline_s=generated - start, mux_s=end - generated)
                record(job, start, end, path, stages, evidence)
                del audio, video
        del result
        TRAJECTORY.clear()
        dist.barrier(device_ids=[RANK])


def main():
    # Some minimal images provide libpython but not Python.h. Use a private
    # extraction of that interpreter's matching development package for JIT.
    include = WORK / "headers" / sysconfig.get_path("include").lstrip("/")
    if (include / "Python.h").exists():
        os.environ["CPATH"] = os.pathsep.join(
            filter(None, [str(include), os.getenv("CPATH")])
        )
    torch.cuda.set_device(DEVICE)
    assert torch.backends.cudnn.version() >= 91500
    assert torch.cuda.device_count() == N and os.environ["NCCL_NVLS_ENABLE"] == "0"
    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    jobs = [j for j in CONFIG["jobs"] if j["id"] in os.environ["B1_JOBS"].split(",")]
    assert jobs and all(j["group"] == GROUP for j in jobs)
    if RANK == 0:
        props = torch.cuda.get_device_properties(0)
        env = dict(
            versions(),
            device=props.name,
            SMs=props.multi_processor_count,
            cc=[props.major, props.minor],
            memory=props.total_memory,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            torch=torch.__version__,
        )
        save(OUT / "runs" / (RUN + ".env.json"), env)
        event("loading", GROUP, device=props.name, SMs=props.multi_processor_count)
    if PROFILE["engine"] == "rba":
        serve(load_rba(), jobs)
    else:
        from omni import loaded

        with loaded(PROFILE, RANK, DEVICE, STAGES, COUNTS, FACTS, text) as generate:
            serve(generate, jobs)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
