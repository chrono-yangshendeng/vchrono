import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(os.environ.get("VCHRONO_MAGI2_DIR", str(Path(__file__).resolve().parent.parent)))
SCRIPTS = Path(__file__).resolve().parent
OUT_CEPH = BASE / "compare_videos"
LOGS = BASE / "logs"
MODEL_PATH = "/data/vchrono_magi2/ckpt"
PROMPT_PATH = SCRIPTS / "vivid_prompt.txt"
FFMPEG = "/data/vchrono_magi2/bin/ffmpeg"
FFPROBE = "/data/vchrono_magi2/bin/ffprobe"

OUT_CEPH.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_health(port, proc, timeout_s=1800):
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError("Server startup timeout")


def probe_mp4(path):
    out = subprocess.check_output(
        [
            FFPROBE, "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,sample_rate,channels",
            "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(out).get("streams", [])
    vid = next((s for s in streams if s.get("codec_type") == "video"), None)
    aud = next((s for s in streams if s.get("codec_type") == "audio"), None)
    assert vid and aud, f"Missing stream in {path}"
    return {"video": vid, "audio": aud, "size_mb": round(os.path.getsize(path) / (1024 * 1024), 3)}


def wait_gpu_clear():
    time.sleep(3)
    for _ in range(10):
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        ).strip()
        if not out:
            return
        time.sleep(2)


def run_sglang_group(group, prompt):
    # Skip if all mp4s already exist on Ceph
    pending = [j for j in group["jobs"] if not (OUT_CEPH / f"{j['id']}.mp4").exists()]
    if not pending:
        print(f"[CMP] SKIP sglang group {group['name']} (all mp4s present)", flush=True)
        return

    port = group["port"]
    srv_log = LOGS / f"cmp_sglang_{group['name']}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["PATH"] = f"/data/vchrono_magi2/bin:/tmp/vchrono/sg/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = "/data/vchrono_magi2/sol_attn_lse:/data/vchrono_magi2/repos/sglang/python"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NCCL_ALGO"] = "^NVLS"
    env["NCCL_NVLS_ENABLE"] = "0"
    env["TRITON_CACHE_DIR"] = "/data/vchrono_magi2/tmp/triton"
    env["FLASHINFER_WORKSPACE_BASE"] = "/data/vchrono_magi2/tmp/flashinfer"
    env["TOKENIZERS_PARALLELISM"] = "false"
    for k, v in group.get("env", {}).items():
        env[k] = str(v)

    cmd = [
        "/tmp/vchrono/sg/bin/python", "-m", "sglang.multimodal_gen.runtime.entrypoints.cli.main",
        "serve", "--model-path", MODEL_PATH,
        "--num-gpus", "4", "--ulysses-degree", "4", "--tp-size", "1",
        "--attention-backend", group["attn"],
        "--use-fsdp-inference", "false", "--warmup-mode", "off",
        "--disable-conditioning-cache",
        "--host", "127.0.0.1", "--port", str(port),
        "--component-residency", "all=component-offload", "text_encoder=layerwise-offload", "dit=resident",
    ]
    if group.get("attn_cfg"):
        cmd += ["--attention-backend-config", json.dumps(group["attn_cfg"])]

    print(f"\n[CMP] START sglang {group['name']}...", flush=True)
    log_f = srv_log.open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    try:
        load_s = wait_health(port, proc)
        print(f"[CMP] sglang {group['name']} READY in {load_s}s", flush=True)

        # Warmup only if needed (2s fast warmup)
        wu_payload = {
            "prompt": prompt,
            "target": {"resolution": "720p", "aspect_ratio": "16:9", "fps": 25, "duration_seconds": group.get("warmup_s", 2)},
            "quality": "high",
            "enable_cache_dit": False,
            "seed": 42,
            "num_inference_steps": 4,
            "guidance_scale": 1,
        }
        t_wu = time.perf_counter()
        wjob = http_json(f"http://127.0.0.1:{port}/v1/videos", wu_payload)
        while True:
            st = http_json(f"http://127.0.0.1:{port}/v1/videos/{wjob['id']}")
            if st["status"] == "completed":
                break
            if st["status"] not in ("queued", "in_progress", "processing", "running"):
                raise RuntimeError(f"Warmup failed: {st}")
            time.sleep(1.0)
        print(f"[CMP] sglang {group['name']} warmup done in {time.perf_counter()-t_wu:.1f}s", flush=True)

        for job in pending:
            jid_name = job["id"]
            payload = {
                "prompt": prompt,
                "target": {
                    "resolution": job["res"],
                    "aspect_ratio": "16:9",
                    "fps": job["fps"],
                    "duration_seconds": job["sec"],
                },
                "quality": "high",
                "enable_cache_dit": job["cache"],
                "seed": 42,
                "num_inference_steps": 16,
                "guidance_scale": 1,
            }
            if job["cache"] and job.get("scm"):
                payload["cache_dit_params"] = {"scm_preset": job["scm"]}
            t0 = time.perf_counter()
            j = http_json(f"http://127.0.0.1:{port}/v1/videos", payload)
            while True:
                st = http_json(f"http://127.0.0.1:{port}/v1/videos/{j['id']}")
                if st["status"] == "completed":
                    break
                if st["status"] not in ("queued", "in_progress", "processing", "running"):
                    raise RuntimeError(f"Job {jid_name} failed: {st}")
                time.sleep(1.0)
            e2e = round(time.perf_counter() - t0, 2)
            dest = OUT_CEPH / f"{jid_name}.mp4"
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/videos/{j['id']}/content", timeout=120) as resp:
                dest.write_bytes(resp.read())
            meta = probe_mp4(dest)
            rec = {"id": jid_name, "label": job["label"], "engine": "sglang", "group": group["name"], "e2e_s": e2e, "meta": meta}
            (OUT_CEPH / f"{jid_name}.json").write_text(json.dumps(rec, indent=2))
            print(f"[CMP] SAVED {dest.name} ({meta['size_mb']} MB, e2e={e2e}s)", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        wait_gpu_clear()


def run_vllm_bf16_lossless():
    dest = OUT_CEPH / "01_lossless_bf16_vllm_r20.mp4"
    if dest.exists():
        print("[CMP] SKIP vllm lossless BF16 (already present)", flush=True)
        return
    # Create a tiny one-off config for bench_vllm_omni_magi2 using vivid_prompt.txt
    helper_py = LOGS / "_run_vllm_cmp.py"
    helper_code = f"""
import gc, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, soundfile as sf, torch, torch.distributed as dist
from vllm.config import LoadConfig, set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.offloader import enable_offload_backend
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

prompt = Path("{PROMPT_PATH}").read_text(encoding="utf-8").strip()
rank = int(os.environ["LOCAL_RANK"])
torch.accelerator.set_device_index(rank)
device = torch.device("cuda", rank)
parallel = DiffusionParallelConfig(
    tensor_parallel_size=1, sequence_parallel_size=4, ulysses_degree=4,
    text_encoder_tp_size=4, vae_patch_parallel_size=4, ulysses_a2a_backend="copy_engine",
)
config = OmniDiffusionConfig(
    model="{MODEL_PATH}", model_class_name="Magi2VideoPipeline", num_gpus=4,
    enable_distributed_layerwise_offload=True, dlo_use_allgather=False, dlo_resident_layers=20,
    pin_cpu_memory=True, dtype=torch.bfloat16, enforce_eager=True, parallel_config=parallel,
    custom_pipeline_args={{"magi2_dlo_retain_resident": True, "magi2_dlo_striped": True}},
)
vllm_config = create_diffusion_vllm_config(device, config)
current_omni_platform.init_diffusion_worker_vllm_config(vllm_config)
with set_forward_context(vllm_config=vllm_config, omni_diffusion_config=config), set_current_vllm_config(vllm_config):
    init_distributed_environment(world_size=4, rank=rank, local_rank=rank, distributed_init_method="env://", backend="nccl")
    backend = None
    try:
        initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=4, tensor_parallel_size=1, ulysses_degree=4)
        model = DiffusersPipelineLoader(LoadConfig(), config).load_model(load_device="cpu", device=device)
        model, backend = enable_offload_backend(config, model, device=device)
        # 2-step warmup + 10s 16-step timed
        for tag, secs, steps in [("warmup", 2, 2), ("main", 10, 16)]:
            sp = OmniDiffusionSamplingParams(seed=42, width=1280, height=720, frame_rate=25, num_inference_steps=steps, extra_args={{"seconds": secs, "aspect_ratio": "16:9", "resolution": "720p"}})
            batch = DiffusionRequestBatch([OmniDiffusionRequest(request_id=tag, prompt={{"prompt": prompt, "multi_modal_data": {{}}}}, sampling_params=sp)])
            dist.barrier(device_ids=[rank])
            t0 = time.perf_counter()
            with torch.inference_mode():
                res = model(batch)
            torch.accelerator.synchronize()
            e2e = round(time.perf_counter() - t0, 2)
            if rank == 0 and tag == "main":
                payload = res.output["payload"]
                frames, audio = payload["video"], payload["audio"]
                with tempfile.TemporaryDirectory() as tmp:
                    wav = os.path.join(tmp, "a.wav")
                    sf.write(wav, audio, 44100)
                    mp4 = os.path.join(tmp, "v.mp4")
                    subprocess.run([
                        "{FFMPEG}", "-y", "-loglevel", "error",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "25", "-i", "pipe:",
                        "-i", wav, "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", "-bf", "0",
                        "-c:a", "aac", "-shortest", mp4
                    ], input=np.ascontiguousarray(frames).tobytes(), check=True)
                    shutil.copy2(mp4, "{dest}")
                rec = {{"id": "01_lossless_bf16_vllm_r20", "label": "Lossless BF16 (vLLM-Omni r=20)", "engine": "vllm-omni", "e2e_s": e2e, "frames": int(frames.shape[0])}}
                Path("{OUT_CEPH}/01_lossless_bf16_vllm_r20.json").write_text(json.dumps(rec, indent=2))
                print(f"[CMP] SAVED 01_lossless_bf16_vllm_r20.mp4 e2e={{e2e}}s", flush=True)
            dist.barrier(device_ids=[rank])
    finally:
        if backend is not None:
            backend.shutdown()
        dist.destroy_process_group()
"""
    helper_py.write_text(helper_code)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    env["PATH"] = f"/data/vchrono_magi2/bin:/tmp/vchrono/vllm_omni/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = "/data/vchrono_magi2/sol_attn_lse:/data/vchrono_magi2/repos/vllm-omni"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NCCL_ALGO"] = "^NVLS"
    env["NCCL_NVLS_ENABLE"] = "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    print("\n[CMP] START vLLM-Omni Lossless BF16 r=20 (10s 720p)...", flush=True)
    with (LOGS / "cmp_vllm_bf16.log").open("w") as lf:
        p = subprocess.run(
            ["/tmp/vchrono/vllm_omni/bin/torchrun", "--standalone", "--nproc-per-node=4", str(helper_py)],
            env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
    print(f"[CMP] END vLLM-Omni BF16 rc={p.returncode}", flush=True)
    wait_gpu_clear()


def compute_metrics_and_grid():
    ref = OUT_CEPH / "01_lossless_bf16_vllm_r20.mp4"
    candidates = [
        ("01_lossless_bf16_vllm_r20", "1. Lossless BF16 (vLLM r=20)"),
        ("02_fp8_dense_sglang", "2. FP8 Dense (FA4)"),
        ("03_fp8_sol_dense_sglang", "3. FP8 + Sol-Attn D3"),
        ("04_nvfp4_mixed_dense_sglang", "4. NVFP4 Mixed Dense"),
        ("05_nvfp4_mixed_s5_sglang", "5. NVFP4 Mixed + S5"),
        ("06_nvfp4_mixed_sol_s5_sglang", "6. NVFP4+Sol+S5 (Best 4x)"),
        ("07_nvfp4_w4a4_s5_sglang", "7. NVFP4 W4A4 + S5"),
        ("08_nvfp4_mixed_s5_540p12fps_sglang", "8. NVFP4+S5 (540p 12.5fps)"),
    ]
    metrics = {}
    if ref.exists():
        # Extract ref audio
        ref_wav = "/tmp/_ref_audio.wav"
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(ref), "-ar", "44100", "-ac", "2", ref_wav], check=True)
        a_ref, _ = sf.read(ref_wav)
        for cid, label in candidates:
            mp4 = OUT_CEPH / f"{cid}.mp4"
            if not mp4.exists():
                continue
            if cid == "01_lossless_bf16_vllm_r20":
                metrics[cid] = {"psnr_db": "Ref", "ssim": 1.0, "pcm_cos": 1.0}
                continue
            # PSNR & SSIM via ffmpeg (scale candidate to 1280x720@25fps if 540p)
            vf = "[0:v]scale=1280:720:flags=bicubic,fps=25[v0];[v0][1:v]ssim=stats_file=-;[v0][1:v]psnr=stats_file=-"
            p = subprocess.run(
                [FFMPEG, "-i", str(mp4), "-i", str(ref), "-lavfi",
                 "[0:v]scale=1280:720:flags=bicubic,fps=25,split=2[a1][a2];[1:v]split=2[b1][b2];[a1][b1]ssim;[a2][b2]psnr",
                 "-f", "null", "-"],
                capture_output=True, text=True
            )
            import re
            m_ssim = re.search(r"All:([0-9.]+)", p.stderr)
            m_psnr = re.search(r"average:([0-9.]+)", p.stderr)
            # Audio PCM cosine
            cw = f"/tmp/_{cid}.wav"
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(mp4), "-ar", "44100", "-ac", "2", cw], check=True)
            a_c, _ = sf.read(cw)
            L = min(len(a_ref), len(a_c))
            x, y = a_ref[:L].ravel(), a_c[:L].ravel()
            cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
            metrics[cid] = {
                "psnr_db": round(float(m_psnr.group(1)), 2) if m_psnr else None,
                "ssim": round(float(m_ssim.group(1)), 4) if m_ssim else None,
                "pcm_cos": round(cos, 4),
            }
        (OUT_CEPH / "quality_metrics.json").write_text(json.dumps(metrics, indent=2))
        print("[CMP] QUALITY METRICS:", json.dumps(metrics, indent=2), flush=True)

    # Build a 2x3 side-by-side comparison grid MP4 (using ref audio track, 1920x720 -> 640x360 per tile)
    grid_ids = [
        ("01_lossless_bf16_vllm_r20", "1. Lossless BF16 (vLLM r=20)"),
        ("02_fp8_dense_sglang", "2. FP8 Dense (FA4)"),
        ("03_fp8_sol_dense_sglang", "3. FP8 + Sol-Attn D3"),
        ("04_nvfp4_mixed_dense_sglang", "4. NVFP4 Mixed Dense"),
        ("06_nvfp4_mixed_sol_s5_sglang", "6. NVFP4+Sol+S5 (Best 4x)"),
        ("07_nvfp4_w4a4_s5_sglang", "7. NVFP4 W4A4 + S5"),
    ]
    avail = [(cid, lbl) for cid, lbl in grid_ids if (OUT_CEPH / f"{cid}.mp4").exists()]
    if len(avail) == 6:
        # Render labeled 6-way grid cleanly using imageio/PIL so we never depend on ffmpeg drawtext/freetype
        import imageio.v3 as iio
        from PIL import Image, ImageDraw
        readers = [iio.imiter(str(OUT_CEPH / f"{cid}.mp4")) for cid, _ in avail]
        grid_mp4 = OUT_CEPH / "00_side_by_side_6way_grid.mp4"
        tmp_vid = "/tmp/_grid_raw.mp4"
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x720", "-r", "25", "-i", "pipe:",
            "-i", str(OUT_CEPH / f"{avail[0][0]}.mp4"),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", tmp_vid,
        ]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        kf_saved = False
        for fidx, frames in enumerate(zip(*readers)):
            canvas = Image.new("RGB", (1920, 720))
            draw = ImageDraw.Draw(canvas)
            for i, (fr, (_, lbl)) in enumerate(zip(frames, avail)):
                tile = Image.fromarray(fr).resize((640, 360), Image.Resampling.BICUBIC)
                ox, oy = (i % 3) * 640, (i // 3) * 360
                canvas.paste(tile, (ox, oy))
                draw.rectangle([ox, oy, ox + 640, oy + 28], fill=(12, 14, 18))
                draw.text((ox + 10, oy + 8), lbl, fill=(255, 255, 255))
            if fidx == 60:  # ~2.4s peak flame frame
                canvas.save(str(OUT_CEPH / "00_keyframe_flame_2.4s.png"))
            if fidx == 175:  # ~7.0s dialogue close-up frame
                canvas.save(str(OUT_CEPH / "00_keyframe_dialogue_7.0s.png"))
                kf_saved = True
            p.stdin.write(np.asarray(canvas).tobytes())
        p.stdin.close()
        p.wait()
        assert p.returncode == 0
        shutil.copy2(tmp_vid, str(grid_mp4))
        print(f"[CMP] SAVED 6-way labeled grid + keyframes: {grid_mp4} (kf={kf_saved})", flush=True)


def main():
    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()

    # 1. Generate Lossless BF16 reference first!
    run_vllm_bf16_lossless()

    # 2. Generate all SGLang quantized/sparse/cached variants on exact same prompt & seed=42
    groups = [
        {
            "name": "fp8_fa4",
            "port": 30100,
            "attn": "fa",
            "env": {"SGLANG_MAGI2_BASE_TIER": "fp8_experts_fast", "SGLANG_MAGI2_SM103_EP_OVERLAP": "1"},
            "jobs": [
                {"id": "02_fp8_dense_sglang", "label": "FP8 Dense (FA4)", "res": "720p", "fps": 25, "sec": 10, "cache": False},
            ],
        },
        {
            "name": "fp8_sol",
            "port": 30101,
            "attn": "sol_attn",
            "attn_cfg": {"tau": 1.0, "dense_steps": 3, "kv_splits": "auto"},
            "warmup_s": 5,
            "env": {"SGLANG_MAGI2_BASE_TIER": "fp8_experts_fast", "SGLANG_MAGI2_SM103_EP_OVERLAP": "1"},
            "jobs": [
                {"id": "03_fp8_sol_dense_sglang", "label": "FP8 + Sol-Attn D3", "res": "720p", "fps": 25, "sec": 10, "cache": False},
            ],
        },
        {
            "name": "nvfp4_mixed_fa4",
            "port": 30102,
            "attn": "fa",
            "env": {"SGLANG_MAGI2_BASE_TIER": "nvfp4_cost", "SGLANG_MAGI2_SM103_EP_OVERLAP": "1"},
            "jobs": [
                {"id": "04_nvfp4_mixed_dense_sglang", "label": "NVFP4 Mixed Dense", "res": "720p", "fps": 25, "sec": 10, "cache": False},
                {"id": "05_nvfp4_mixed_s5_sglang", "label": "NVFP4 Mixed + S5", "res": "720p", "fps": 25, "sec": 10, "cache": True, "scm": "magi2_s5"},
                {"id": "08_nvfp4_mixed_s5_540p12fps_sglang", "label": "NVFP4 Mixed + S5 (540p 12.5fps)", "res": "540p", "fps": 12.5, "sec": 10, "cache": True, "scm": "magi2_s5"},
            ],
        },
        {
            "name": "nvfp4_mixed_sol",
            "port": 30103,
            "attn": "sol_attn",
            "attn_cfg": {"tau": 1.0, "dense_steps": 3, "kv_splits": "auto"},
            "warmup_s": 5,
            "env": {"SGLANG_MAGI2_BASE_TIER": "nvfp4_cost", "SGLANG_MAGI2_SM103_EP_OVERLAP": "1"},
            "jobs": [
                {"id": "06_nvfp4_mixed_sol_s5_sglang", "label": "NVFP4 Mixed + Sol D3 + S5", "res": "720p", "fps": 25, "sec": 10, "cache": True, "scm": "magi2_s5"},
            ],
        },
        {
            "name": "nvfp4_w4a4_fa4",
            "port": 30104,
            "attn": "fa",
            "env": {"SGLANG_MAGI2_BASE_TIER": "nvfp4_w4a4", "SGLANG_MAGI2_SM103_EP_OVERLAP": "1"},
            "jobs": [
                {"id": "07_nvfp4_w4a4_s5_sglang", "label": "NVFP4 W4A4 + S5", "res": "720p", "fps": 25, "sec": 10, "cache": True, "scm": "magi2_s5"},
            ],
        },
    ]
    for g in groups:
        run_sglang_group(g, prompt)

    compute_metrics_and_grid()
    print("\n[CMP] ALL VISUAL COMPARISON VIDEOS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
