import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meter import GpuMeter, probe_mp4

from vllm.config import LoadConfig, set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.offloader import enable_offload_backend
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

MODEL_PATH = "/data/vchrono_magi2/ckpt"
PROMPT_PATH = Path("/data/vchrono_magi2/repos/MAGI-2/assets/sample_000.txt")
RES_DIR = Path(os.environ.get("VCHRONO_MAGI2_DIR", str(Path(__file__).resolve().parent.parent))) / "results"
OUT_DIR = Path("/data/vchrono_magi2/outputs")
FFMPEG = "/data/vchrono_magi2/bin/ffmpeg"

SIZES = {
    "720p": (1280, 720),
    "540p": (896, 512),
}


def save_mp4(path, frames, fps, audio, sample_rate=44100):
    T, H, W, _ = frames.shape
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        sf.write(wav, audio, sample_rate)
        staged = os.path.join(tmp, "video.mp4")
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:",
            "-i", wav,
            "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", "-bf", "0",
            "-c:a", "aac", "-shortest", staged,
        ]
        subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
        shutil.move(staged, str(path))


def _memory():
    return dict(
        allocated_gib=torch.accelerator.memory_allocated() / 2**30,
        reserved_gib=torch.accelerator.memory_reserved() / 2**30,
        peak_gib=torch.accelerator.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.accelerator.max_memory_reserved() / 2**30,
    )


def _ranks(device, **values):
    local = torch.tensor([list(values.values())], device=device, dtype=torch.float64)
    if dist.get_world_size() == 1:
        return [dict(zip(values, local[0].tolist()))]
    all_values = local.new_empty((dist.get_world_size(), len(values)))
    dist.all_gather_into_tensor(all_values, local)
    return [dict(zip(values, row)) for row in all_values.tolist()]


def make_batch(prompt, w):
    width, height = SIZES[w["resolution"]]
    extra = {
        "seconds": w["seconds"],
        "aspect_ratio": "16:9",
        "resolution": w["resolution"],
    }
    sampling = OmniDiffusionSamplingParams(
        seed=42,
        width=width,
        height=height,
        frame_rate=w["fps"],
        num_inference_steps=w.get("steps", 16),
        extra_args=extra,
    )
    item = OmniDiffusionRequest(
        request_id=w["case_id"],
        prompt={"prompt": prompt, "multi_modal_data": {}},
        sampling_params=sampling,
    )
    return DiffusionRequestBatch([item])


def measure_one(model, prompt, w, device, gpu_ids, is_warmup=False):
    batch = make_batch(prompt, w)
    gc.collect()
    torch.accelerator.synchronize()
    stamps = [torch.Event(device=device, enable_timing=True) for _ in range(6)]

    def timed(method, i):
        def invoke(*a, **kw):
            stamps[i].record()
            val = method(*a, **kw)
            stamps[i + 1].record()
            return val
        return invoke

    meter = None
    if dist.get_rank() == 0:
        # Track parent torchrun process so RSS captures all rank workers
        meter = GpuMeter(gpu_ids, track_pids=[os.getppid()])

    with (
        torch.inference_mode(),
        patch.object(model, "_shared_conditions", timed(model._shared_conditions, 0)),
        patch.object(model, "_denoise", timed(model._denoise, 2)),
        patch.object(model, "_decode_outputs", timed(model._decode_outputs, 4)),
    ):
        if dist.get_world_size() > 1:
            dist.barrier(device_ids=[device.index])
        torch.accelerator.reset_peak_memory_stats()
        t0 = time.perf_counter()
        result = model(batch)
        torch.accelerator.synchronize()
        elapsed = time.perf_counter() - t0

    times = [stamps[i].elapsed_time(stamps[i + 1]) / 1000.0 for i in (0, 2, 4)]
    stats = _ranks(device, seconds=elapsed, encode_s=times[0], denoise_s=times[1], decode_s=times[2], **_memory())
    hw = meter.finish() if meter is not None else None

    if dist.get_rank() == 0:
        payload = result.output["payload"]
        video, audio = payload["video"], payload["audio"]
        assert video.dtype == np.uint8 and video.ndim == 4, f"Unexpected video {video.shape} {video.dtype}"
        assert audio.dtype == np.float32 and audio.shape[1] == 2 and np.isfinite(audio).all(), f"Unexpected audio {audio.shape}"
        mp4_s = 0.0
        media = None
        if not is_warmup:
            mp4_path = OUT_DIR / f"{w['case_id']}.mp4"
            t_mp4 = time.perf_counter()
            save_mp4(mp4_path, video, w["fps"], audio, 44100)
            mp4_s = round(time.perf_counter() - t_mp4, 3)
            media = probe_mp4(mp4_path)
        e2e_s = round(max(x["seconds"] for x in stats), 3)
        nb_frames = int(video.shape[0])
        return {
            "e2e_s": e2e_s,
            "mp4_encode_s": mp4_s,
            "e2e_with_mp4_s": round(e2e_s + mp4_s, 3),
            "stages": {
                "encode_s": round(max(x["encode_s"] for x in stats), 3),
                "denoise_s": round(max(x["denoise_s"] for x in stats), 3),
                "decode_s": round(max(x["decode_s"] for x in stats), 3),
            },
            "torch_peak_allocated_gib": round(max(x["peak_gib"] for x in stats), 3),
            "torch_peak_reserved_gib": round(max(x["peak_reserved_gib"] for x in stats), 3),
            "hw": hw,
            "media": media,
            "nb_frames": nb_frames,
            "audio_samples": int(audio.shape[0]),
            "fps_effective": round(nb_frames / e2e_s, 4) if e2e_s > 0 else None,
            "rtf": round(e2e_s / w["seconds"], 3),
            "ranks": stats,
        }
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config_json).read_text())
    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()

    world = cfg["num_gpus"]
    tp = cfg.get("tp", 1)
    ulysses = cfg["ulysses"]
    assert tp * ulysses == world
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    gpu_ids = list(range(world))

    dlo = cfg.get("dlo", True)
    res_layers = cfg.get("dlo_resident_layers", 0)
    retain = cfg.get("dlo_retain_resident", False)
    striped = cfg.get("dlo_striped", False)
    text_tp = cfg.get("text_encoder_tp_size", world)
    vae_size = cfg.get("vae_patch_parallel_size", world)
    copy_engine = cfg.get("copy_engine", False)
    sol_attn = cfg.get("sol_attn", False)
    cache_dit = cfg.get("cache_dit", False)

    parallel = DiffusionParallelConfig(
        tensor_parallel_size=tp,
        sequence_parallel_size=ulysses,
        ulysses_degree=ulysses,
        text_encoder_tp_size=text_tp,
        vae_patch_parallel_size=vae_size,
        ulysses_a2a_backend="copy_engine" if copy_engine else "auto",
    )

    custom_args = {}
    if retain:
        custom_args["magi2_dlo_retain_resident"] = True
    if striped:
        custom_args["magi2_dlo_striped"] = True

    extra_cfg = {}
    if sol_attn:
        extra_cfg["diffusion_attention_config"] = {"per_role": {"self": {"backend": "SOL_ATTN"}}}
    if cache_dit:
        extra_cfg["cache_backend"] = "cache_dit"
        if cfg.get("cache_config"):
            extra_cfg["cache_config"] = cfg["cache_config"]

    config = OmniDiffusionConfig(
        model=MODEL_PATH,
        model_class_name="Magi2VideoPipeline",
        num_gpus=world,
        enable_distributed_layerwise_offload=dlo,
        dlo_use_allgather=False,
        dlo_resident_layers=res_layers,
        pin_cpu_memory=cfg.get("pin_cpu_memory", False),
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=parallel,
        custom_pipeline_args=custom_args,
        **extra_cfg,
    )

    vllm_config = create_diffusion_vllm_config(device, config)
    current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)
    with (
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=config),
        set_current_vllm_config(vllm_config),
    ):
        init_distributed_environment(
            world_size=world, rank=rank, local_rank=rank, distributed_init_method="env://", backend="nccl"
        )
        backend = None
        try:
            RES_DIR.mkdir(parents=True, exist_ok=True)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            initialize_model_parallel(
                data_parallel_size=1,
                sequence_parallel_size=ulysses,
                tensor_parallel_size=tp,
                ulysses_degree=ulysses,
            )
            load_meter = GpuMeter(gpu_ids, track_pids=[os.getppid()]) if rank == 0 else None
            t_load = time.perf_counter()
            load_device = "cpu" if dlo else str(device)
            model = DiffusersPipelineLoader(LoadConfig(), config).load_model(load_device=load_device, device=device)
            if dlo:
                model, backend = enable_offload_backend(config, model, device=device)
                if backend is None or not backend.enabled:
                    raise RuntimeError("DLO backend not enabled")
            cache_backend_obj = None
            if cache_dit:
                from vllm_omni.diffusion.cache.selector import get_cache_backend
                cache_backend_obj = get_cache_backend(config.cache_backend, config.cache_config)
                if cache_backend_obj is not None:
                    cache_backend_obj.enable(model)
            torch.accelerator.synchronize()
            if world > 1:
                dist.barrier(device_ids=[rank])
            cold_load_s = round(time.perf_counter() - t_load, 2)
            load_hw = load_meter.finish() if load_meter is not None else None
            if rank == 0:
                print(
                    f"[vLLM-Omni:{cfg['name']}] LOADED in {cold_load_s}s, VRAM={load_hw['peak_vram_gib']} GiB, RSS={load_hw['peak_rss_gib']} GiB",
                    flush=True,
                )

            for idx, wu in enumerate(cfg.get("warmups", [])):
                if cache_backend_obj is not None:
                    cache_backend_obj.refresh(model, num_inference_steps=wu.get("steps", 16))
                if rank == 0:
                    print(f"[vLLM-Omni:{cfg['name']}] warmup {idx}: {wu}...", flush=True)
                wr = measure_one(model, prompt, wu, device, gpu_ids, is_warmup=True)
                if rank == 0:
                    print(f"[vLLM-Omni:{cfg['name']}] warmup {idx} done in {wr['e2e_s']}s (VRAM {wr['hw']['peak_vram_gib']} GiB)", flush=True)

            for w in cfg["workloads"]:
                if cache_backend_obj is not None:
                    cache_backend_obj.refresh(model, num_inference_steps=w.get("steps", 16))
                cid = w["case_id"]
                if rank == 0:
                    print(f"[vLLM-Omni:{cfg['name']}] running {cid}...", flush=True)
                res = measure_one(model, prompt, w, device, gpu_ids, is_warmup=False)
                if rank == 0:
                    rec = {
                        "case_id": cid,
                        "engine": "vllm-omni",
                        "server_profile": cfg["name"],
                        "hardware": "NVIDIA GB200 (185 GiB HBM3e, sm_100, Grace NVLink-C2C)",
                        "num_gpus": world,
                        "ulysses": ulysses,
                        "tp": tp,
                        "precision": "bf16",
                        "attention_backend": "sol_attn" if sol_attn else "fa",
                        "cache_dit": cache_dit,
                        "resident_layers": res_layers,
                        "dlo_striped": striped,
                        "copy_engine": copy_engine,
                        "text_encoder_tp_size": text_tp,
                        "vae_patch_parallel_size": vae_size,
                        "cold_load_s": cold_load_s,
                        "load_hw": load_hw,
                        "workload": w,
                        "status": "ok",
                        **res,
                    }
                    (RES_DIR / f"{cid}.json").write_text(json.dumps(rec, indent=2))
                    print(
                        f"[vLLM-Omni:{cfg['name']}] {cid} OK: e2e={res['e2e_s']}s, stages={res['stages']}, fps={res['fps_effective']}, vram={res['hw']['peak_vram_gib']} GiB, rss={res['hw']['peak_rss_gib']} GiB",
                        flush=True,
                    )
                if world > 1:
                    dist.barrier(device_ids=[rank])
        finally:
            try:
                if backend is not None:
                    backend.shutdown()
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()


if __name__ == "__main__":
    main()
