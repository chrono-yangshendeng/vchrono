import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meter import GpuMeter, probe_mp4

MODEL_PATH = "/data/vchrono_magi2/ckpt"
PROMPT_PATH = Path("/data/vchrono_magi2/repos/MAGI-2/assets/sample_000.txt")
RES_DIR = Path(os.environ.get("VCHRONO_MAGI2_DIR", str(Path(__file__).resolve().parent.parent))) / "results"
LOG_DIR = Path(os.environ.get("VCHRONO_MAGI2_DIR", str(Path(__file__).resolve().parent.parent))) / "logs"
OUT_DIR = Path("/data/vchrono_magi2/outputs")


def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def http_download(url, dest, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        Path(dest).write_bytes(resp.read())


def wait_health(port, proc, timeout_s=1800):
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server not healthy after {timeout_s}s")


def parse_stage_times(log_text):
    stages = {}
    for m in re.finditer(r"\[([^\]]+Stage)\]\s+finished in ([0-9.]+)\s*seconds", log_text):
        stages[m.group(1)] = float(m.group(2))
    for m in re.finditer(r"Stage \[([^\]]+)\] finished in ([0-9.]+)s", log_text):
        stages[m.group(1)] = float(m.group(2))
    m_tot = re.findall(r"Pipeline executed in ([0-9.]+)\s*s", log_text)
    if m_tot:
        stages["pipeline_reported_s"] = float(m_tot[-1])
    sol_hits = len(re.findall(r"MAGI-2 Sol attention active", log_text))
    cache_hits = len(re.findall(r"Attached Magi2AsymCacheController", log_text))
    return stages, sol_hits, cache_hits


def run_request(port, prompt, w, srv_log_path, server_pid, gpu_ids, run_tag):
    dur = w["seconds"]
    res = w["resolution"]
    fps = w["fps"]
    quality = w["quality"]
    cache = w.get("enable_cache_dit", False)
    scm = w.get("scm_preset")
    steps = w.get("steps", 16)
    payload = {
        "prompt": prompt,
        "target": {
            "resolution": res,
            "aspect_ratio": "16:9",
            "fps": fps,
            "duration_seconds": dur,
        },
        "quality": quality,
        "enable_cache_dit": cache,
        "seed": 42,
        "num_inference_steps": steps,
        "guidance_scale": 1,
    }
    if cache and scm:
        payload["cache_dit_params"] = {"scm_preset": scm}

    log_offset = srv_log_path.stat().st_size if srv_log_path.exists() else 0
    meter = GpuMeter(gpu_ids, track_pids=[server_pid])
    t0 = time.perf_counter()
    job = http_json(f"http://127.0.0.1:{port}/v1/videos", payload, timeout=60)
    jid = job["id"]
    while True:
        st = http_json(f"http://127.0.0.1:{port}/v1/videos/{jid}", timeout=30)
        status = st.get("status")
        if status == "completed":
            break
        if status not in ("queued", "in_progress", "processing", "running"):
            meter.finish()
            raise RuntimeError(f"Job {jid} failed: {st}")
        time.sleep(0.5)
    e2e_s = round(time.perf_counter() - t0, 3)
    hw = meter.finish()
    mp4_path = OUT_DIR / f"{run_tag}.mp4"
    http_download(f"http://127.0.0.1:{port}/v1/videos/{jid}/content", mp4_path)
    media = probe_mp4(mp4_path)
    with srv_log_path.open("r", errors="replace") as f:
        f.seek(log_offset)
        delta_log = f.read()
    stages, sol_hits, cache_hits = parse_stage_times(delta_log)
    nb_frames = int(media["video"].get("nb_frames", 0) or 0)
    return {
        "job_id": jid,
        "job_response": st,
        "e2e_s": e2e_s,
        "inference_time_s": st.get("inference_time_s"),
        "stages": stages,
        "sol_active_hits": sol_hits,
        "cache_controller_hits": cache_hits,
        "hw": hw,
        "media": media,
        "nb_frames": nb_frames,
        "fps_effective": round(nb_frames / e2e_s, 4) if nb_frames and e2e_s > 0 else None,
        "rtf": round(e2e_s / dur, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config_json).read_text())
    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    name = cfg["name"]
    num_gpus = cfg["num_gpus"]
    gpu_ids = list(range(num_gpus))
    port = cfg.get("port", 30000)
    srv_log = LOG_DIR / f"sglang_{name}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_ids)
    env["PATH"] = f"/data/vchrono_magi2/bin:/tmp/vchrono/sg/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = "/data/vchrono_magi2/sol_attn_lse:/data/vchrono_magi2/repos/sglang/python"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NCCL_ALGO"] = "^NVLS"
    env["NCCL_NVLS_ENABLE"] = "0"
    env["SGLANG_DIFFUSION_STAGE_LOGGING"] = "1"
    env["SGLANG_DIFFUSION_SYNC_STAGE_PROFILING"] = "1"
    env["TRITON_CACHE_DIR"] = "/data/vchrono_magi2/tmp/triton"
    env["FLASHINFER_WORKSPACE_BASE"] = "/data/vchrono_magi2/tmp/flashinfer"
    env["TOKENIZERS_PARALLELISM"] = "false"
    for k, v in cfg.get("env", {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)

    cmd = [
        "/tmp/vchrono/sg/bin/python",
        "-m",
        "sglang.multimodal_gen.runtime.entrypoints.cli.main",
        "serve",
        "--model-path",
        MODEL_PATH,
        "--num-gpus",
        str(num_gpus),
        "--ulysses-degree",
        str(cfg["ulysses"]),
        "--tp-size",
        str(cfg.get("tp", 1)),
        "--attention-backend",
        cfg.get("attention_backend", "fa"),
        "--use-fsdp-inference",
        "false",
        "--warmup-mode",
        "off",
        "--disable-conditioning-cache",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if cfg.get("attention_backend_config"):
        cmd += ["--attention-backend-config", json.dumps(cfg["attention_backend_config"])]
    cmd += cfg.get("extra_args", [])

    print(f"[SGLang:{name}] launching: {' '.join(cmd)}", flush=True)
    log_f = srv_log.open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    try:
        load_meter = GpuMeter(gpu_ids, track_pids=[proc.pid])
        cold_load_s = wait_health(port, proc)
        load_hw = load_meter.finish()
        print(
            f"[SGLang:{name}] READY in {cold_load_s}s, load VRAM={load_hw.get('peak_vram_gib')} GiB, RSS={load_hw.get('peak_rss_gib')} GiB",
            flush=True,
        )

        for idx, wu in enumerate(cfg.get("warmups", [])):
            print(f"[SGLang:{name}] warmup {idx}: {wu}...", flush=True)
            wr = run_request(port, prompt, wu, srv_log, proc.pid, gpu_ids, f"warmup_{name}_{idx}")
            print(
                f"[SGLang:{name}] warmup {idx} done in {wr['e2e_s']}s (VRAM {wr['hw']['peak_vram_gib']} GiB, sol={wr['sol_active_hits']}, cache={wr['cache_controller_hits']})",
                flush=True,
            )

        for w in cfg["workloads"]:
            cid = w["case_id"]
            out_json = RES_DIR / f"{cid}.json"
            print(f"[SGLang:{name}] running {cid}...", flush=True)
            try:
                res = run_request(port, prompt, w, srv_log, proc.pid, gpu_ids, cid)
                rec = {
                    "case_id": cid,
                    "engine": "sglang",
                    "server_profile": name,
                    "hardware": "NVIDIA GB200 (185 GiB HBM3e, sm_100, Grace NVLink-C2C)",
                    "num_gpus": num_gpus,
                    "ulysses": cfg["ulysses"],
                    "tp": cfg.get("tp", 1),
                    "precision": cfg["precision"],
                    "attention_backend": cfg.get("attention_backend", "fa"),
                    "resident_layers": cfg.get("resident_layers"),
                    "cold_load_s": cold_load_s,
                    "load_hw": load_hw,
                    "workload": w,
                    "status": "ok",
                    **res,
                }
                out_json.write_text(json.dumps(rec, indent=2))
                print(
                    f"[SGLang:{name}] {cid} OK: e2e={res['e2e_s']}s, fps={res['fps_effective']}, vram={res['hw']['peak_vram_gib']} GiB, rss={res['hw']['peak_rss_gib']} GiB, stages={res['stages']}",
                    flush=True,
                )
            except Exception as e:
                rec = {
                    "case_id": cid,
                    "engine": "sglang",
                    "server_profile": name,
                    "num_gpus": num_gpus,
                    "workload": w,
                    "status": "error",
                    "error": repr(e),
                }
                out_json.write_text(json.dumps(rec, indent=2))
                print(f"[SGLang:{name}] {cid} ERROR: {e}", flush=True)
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
        time.sleep(3)


if __name__ == "__main__":
    main()
