"""One local SP/EP rank. Invoked only by run.py after the allocation checks."""

import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from check_env import HERE, LOCAL, save, sha
from packing import denoise
from timing import Timeline

ROOT = Path(os.environ["TRACK_C"])
RANK = int(os.environ["C_RANK"])
SLOT = int(os.environ["TRACK_SLOT"])
INPUTS = json.loads((HERE / "inputs.json").read_text())
clock = time.perf_counter


def initialize(precision, port, kv):
    from sglang.multimodal_gen.runtime.platforms import initialize_current_platform

    initialize_current_platform()
    torch.cuda.set_device(RANK)
    from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu
    from sglang.multimodal_gen.runtime.server_args.server_args import (
        configure_media_url_policy,
        prepare_server_args,
        set_global_server_args,
    )

    gpu.set_cuda_arch()
    args = prepare_server_args(
        [
            "--model-path",
            str(LOCAL / "stage/ckpt"),
            "--num-gpus",
            "4",
            "--ulysses-degree",
            "4",
            "--tp-size",
            "1",
            "--attention-backend",
            "fa",
            "--use-fsdp-inference",
            "false",
            "--warmup-mode",
            "off",
            "--disable-conditioning-cache",
            "--pin-cpu-memory",
            "false",
            "--host",
            "127.0.0.1",
            "--batching-mode",
            "dynamic",
            "--batching-max-size",
            "8",
            "--component-residency",
            "all=component-offload",
            "text_encoder=layerwise-offload",
            "dit=resident",
        ]
    )
    assert not args.pin_cpu_memory and args.tp_size == 1 and args.ulysses_degree == 4
    set_global_server_args(args)
    configure_media_url_policy(args)
    gpu.configure_logger(args)
    started = clock()
    worker = gpu.GPUWorker(local_rank=RANK, rank=RANK, master_port=port, server_args=args)
    pipeline = worker.pipeline
    stage = next(s for s in pipeline.stages if type(s).__name__ == "Magi2BaseDenoisingStage")
    model = stage.transformer
    assert model.size == 4 and model.rank == RANK
    experts = [b.mlp.moe_mlp.experts for b in model.blocks if hasattr(b.mlp, "moe_mlp")]
    assert len(experts) == 36
    if precision == "fp8":
        assert all(e.grouped_fp8 and e._w13_q is not None for e in experts)
    else:
        assert all(e._blackwell_fp4 is not None for e in experts)
    if kv:
        for block in model.blocks:
            if hasattr(block.mlp, "chunk_rows"):
                block.mlp.chunk_rows = 16384
    dist.barrier()
    torch.cuda.synchronize()
    # Count actual unique CUDA storages, not logical element counts of aliased
    # parameters or the entire post-load footprint as expert weights.
    seen, storage = set(), Counter()
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        if not tensor.is_cuda:
            continue
        buf = tensor.untyped_storage()
        if buf.data_ptr() in seen:
            continue
        seen.add(buf.data_ptr())
        category = "non_routed"
        if ".moe_mlp.experts." in name:
            category = "expert_codes" if name.endswith(("_q", "w1_q", "w2_q")) else "expert_metadata"
        storage[category] += buf.nbytes()
    save(
        ROOT / "sessions" / (os.environ["C_SESSION"] + f".rank{RANK}.json"),
        {
            "storage_bytes": dict(storage),
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "free_total": torch.cuda.mem_get_info(),
            "load_peak_allocated": torch.cuda.max_memory_allocated(),
            "device": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": sys.version.split()[0],
            "flashinfer": version("flashinfer-python"),
            "fa4": version("flash-attn-4"),
        },
    )
    if RANK == 0:
        info = {
            "load_s": clock() - started,
            "dynamic": args.pipeline_config.supports_dynamic_batching(),
            "batching_mode": args.batching_mode,
            "batching_max_size": args.batching_max_size,
            "pipeline": type(pipeline).__name__,
            "layers": len(model.blocks),
            "ep": 4,
            "sp": 4,
            "expert_layers": len(experts),
            "heads": experts[0].num_heads,
            "per_head": experts[0].num_experts_per_head,
            "precision": precision,
            "kv_offload": kv,
            "pin_cpu_memory": args.pin_cpu_memory,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "resident_allocated": torch.cuda.memory_allocated(),
        }
        save(ROOT / "sessions" / (os.environ["C_SESSION"] + ".json"), info)
        print("READY", json.dumps(info), flush=True)
    return args, pipeline, stage


def request(args, job, ident, idx):
    from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import (
        VideoGenerationsRequest,
        _build_video_sampling_params,
    )
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request

    p = INPUTS["prompts"][f"{ident}_{job['seconds']}"]
    seed = p["seed"] + job.get("salt", 0)
    if job["kind"] == "perturb" and idx != 0:
        seed += 10000
    data = {
        "prompt": p["text"],
        "seed": seed,
        "num_inference_steps": job["steps"],
        "guidance_scale": 1,
        "quality": "high",
        "output_compression": 64,
        "enable_cache_dit": job["s5"],
        "target": {
            "resolution": f"{job['res']}p",
            "aspect_ratio": "16:9",
            "fps": 12.5 if job["res"] == 540 else 25,
            "duration_seconds": job["seconds"],
        },
    }
    if job["s5"]:
        data["cache_dit_params"] = {"scm_preset": "magi2_s5"}
    sampling = _build_video_sampling_params(f"{job['id']}-{idx}", VideoGenerationsRequest(**data))
    req = prepare_request(args, sampling)
    # The shared schema holds integer fps until this model-owned queue hook.
    sampling.prepare_video_request_for_queue(req)
    assert sampling.seed == seed and sampling.prompt == p["text"]
    assert req.num_inference_steps == job["steps"] and req.guidance_scale == 1
    assert req.fps == data["target"]["fps"]
    assert req.num_frames == sampling._aligned_frames(job["seconds"] * req.fps, req.fps)
    return req, {"scene": ident, "seed": seed, "sha256": p["sha256"]}


@contextmanager
def batch_mode(stage, requests, trace, sol):
    """Use the normal per-stage residency lifecycle once, including B=1."""
    cls = type(stage)
    original = cls._denoise_once

    def grouped(self, rows, args):
        assert len(rows) == len(requests) and all(x is y for x, y in zip(rows, requests))
        self(rows[0], args)
        return rows

    def once(self, batch, args, *, transformer, **kw):
        assert batch is requests[0] and not kw
        if trace.stable:
            from stable import fixed_linear

            with fixed_linear():
                return denoise(self, requests, transformer, trace, sol)
        return denoise(self, requests, transformer, trace, sol)

    assert "run_grouped_requests" not in vars(cls)
    cls._denoise_once = once
    cls.run_grouped_requests = grouped
    try:
        yield
    finally:
        del cls.run_grouped_requests
        cls._denoise_once = original


def encode(path, result, req, start):
    from sglang.multimodal_gen.runtime.entrypoints.utils import save_outputs

    assert len(result.output) == 1
    save_outputs(
        result.output,
        req.data_type,
        req.fps,
        True,
        lambda _: str(path),
        audio=result.audio,
        audio_sample_rate=result.audio_sample_rate,
        output_compression=64,
        x264_preset=req.x264_preset,
    )
    return clock() - start


def probe(path, job):
    streams = json.loads(
        subprocess.check_output(
            [
                str(LOCAL / "bin/ffprobe"),
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                (
                    "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,nb_read_frames,"
                    "duration,start_time,sample_rate,channels"
                ),
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    (video,) = [s for s in streams if s["codec_type"] == "video"]
    (audio,) = [s for s in streams if s["codec_type"] == "audio"]
    assert int(video["nb_frames"]) == int(video["nb_read_frames"]) > 0
    assert int(audio["nb_read_frames"]) > 0 and audio["channels"] == 2
    assert int(audio["sample_rate"]) == 44100
    assert all(abs(float(s["duration"]) - job["seconds"]) < 0.31 for s in streams)
    assert abs(float(video["duration"]) - float(audio["duration"])) < 0.25
    assert (video["width"], video["height"]) == ((896, 512) if job["res"] == 540 else (1280, 720))
    with path.open("rb") as f:
        crf = re.search(rb"\bcrf=(\d+(?:\.\d+)?)", f.read(1 << 20))
    assert crf and float(crf[1]) == 18, path.name
    return {"video": video, "audio": audio, "crf": 18, "bytes": path.stat().st_size, "sha256": sha(path)}


def paired_gate(job):
    folder = ROOT / "pairs" / job["pair"]
    folder.mkdir(exist_ok=True, parents=True)
    (folder / f"slot{SLOT}").touch(exist_ok=False)
    deadline = clock() + 2100
    while not (folder / f"slot{1 - SLOT}").exists():
        if clock() > deadline or (folder.parent / "aborted").exists():
            raise RuntimeError("Missing concurrent replica; refusing an unpaired data point")
        time.sleep(0.02)


def measure(args, pipeline, stage, job, folder):
    requests, descriptors = zip(
        *[request(args, job, ident, idx) for idx, ident in enumerate(job["prompts"])]
    )
    requests = list(requests)
    mode = "sol_attn" if job["sol"] else "fa"
    args.attention_backend = mode
    args.attention_backend_config = (
        {"tau": 1.0, "dense_steps": 3, "kv_splits": "auto", "min_seq_len": 32768} if job["sol"] else {}
    )
    if args.component_attention_backends and "transformer" in args.component_attention_backends:
        args.component_attention_backends["transformer"] = mode
    model = stage.transformer
    model.sol_attn_stats.reset()
    trace = Timeline(folder, RANK, diagnostic=job["kind"] in ("profile", "replay"))
    trace.stable = job.get("stable", False)
    trace.replay = job["kind"] == "replay"
    native = job["kind"] == "native"
    from contextlib import nullcontext

    with (
        trace.install(model),
        nullcontext() if native else batch_mode(stage, requests, trace, job["sol"]),
        torch.no_grad(),
    ):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if RANK == 0 and "pair" in job:
            paired_gate(job)
        dist.barrier()
        torch.cuda.synchronize()
        start_utc = time.time()
        start = clock()
        if RANK == 0:
            save(
                folder / "begin.json",
                {"start": start, "utc": start_utc, "job": job, "requests": descriptors},
            )
            print("TIMING", job["id"], flush=True)
        if trace.diagnostic:
            # All original stages through the first five real Euler steps; no synthetic videos.
            stages = pipeline.stages
            assert type(stages[-1]).__name__ == "Magi2BaseDecodingStage"
            pipeline._install_component_residency_manager(args)
            pipeline.executor.execute_with_profiling(stages[:-1], requests[0], args)
            results = None
        else:
            results = pipeline.forward_batch(requests, args)
        torch.cuda.synchronize()
        pipeline_s = clock() - start
        if RANK == 0 and results is not None:
            assert len(results) == len(requests)
            paths = [folder / f"{ident}.mp4" for ident in job["prompts"]]
            with ThreadPoolExecutor(max_workers=min(4, len(paths))) as pool:
                futures = [
                    pool.submit(encode, path, result, req, start)
                    for path, result, req in zip(paths, results, requests)
                ]
                latencies = [f.result() for f in futures]
        else:
            latencies = []
        elapsed = max(latencies, default=pipeline_s)
        if RANK == 0:
            save(
                folder / "end.json",
                {
                    "end": start + elapsed,
                    "utc": start_utc + elapsed,
                    "wall_s": elapsed,
                    "latency_s": latencies,
                    "pipeline_s": pipeline_s,
                    "mux_s": elapsed - pipeline_s,
                },
            )
        trace.export(model.sol_attn_stats.as_dict())
        if not native:
            assert len(trace.native_calls) == len(trace.steps) > 0
            assert all(n == trace.layout.valid + trace.layout.pad for n in trace.native_calls)
        if RANK == 0:
            if job["latents"]:
                for ident, req in zip(job["prompts"], requests):
                    np.savez(
                        folder / f"{ident}.npz",
                        video=req.latents.float().cpu().numpy(),
                        audio=req.audio_latents.float().cpu().numpy(),
                    )
            if results is not None:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    vids = dict(zip(job["prompts"], pool.map(lambda p: probe(p, job), paths)))
                save(folder / "streams.json", vids)
    dist.barrier()
    if RANK == 0:
        save(folder / "complete.json", {"session": os.environ["C_SESSION"]})
        print(
            "SAVED",
            job["id"],
            round(elapsed, 3),
            "s",
            "steps",
            len(trace.steps),
            "sol",
            model.sol_attn_stats.as_dict(),
            "max allocated GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 3),
            flush=True,
        )


def main():
    session = json.loads(Path(sys.argv[1]).read_text())
    folder = ROOT / "sessions"
    try:
        args, pipeline, stage = initialize(session["precision"], session["port"], session["kv"])
        for job in session["jobs"]:
            folder = ROOT / job["dir"]
            folder.mkdir(exist_ok=True, parents=True)
            measure(args, pipeline, stage, job, folder)
            torch.cuda.empty_cache()
        dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001 - preserve the failure before terminating this rank.
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        reason = str(exc).splitlines()[0][:1200] if str(exc) else type(exc).__name__
        if not is_oom:
            reason = type(exc).__name__  # full private traceback remains in the session log
        save(
            folder / f"error-r{RANK}.json",
            {
                "oom": is_oom,
                "reason": reason,
                "rank": RANK,
                "end": clock(),
                "utc": time.time(),
                "allocated": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
            },
        )
        import traceback

        traceback.print_exc()
        # Exit before a distributed process-group destructor waits for a lost peer.
        sys.stderr.flush()
        os._exit(42 if is_oom else 1)


if __name__ == "__main__":
    main()
