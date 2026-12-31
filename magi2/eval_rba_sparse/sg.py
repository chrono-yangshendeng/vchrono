"""Same loopback API and compression setting as A1; add per-rank stage timing."""

import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from measure import (
    CONFIG,
    OUT,
    RUN,
    WORK,
    clock,
    event,
    profile_for,
    prompt,
    record,
    save,
    sglang_stages,
    versions,
)

GROUP = os.environ["B1_GROUP"]
P = profile_for(GROUP)
PORT = int(os.getenv("B1_PORT", "32489"))
URL = f"http://127.0.0.1:{PORT}"


def instrument():
    """Use only on a dedicated, disposable checkout. No edits to installed packages."""
    runtime = WORK / "repos/sglang/python/sglang/multimodal_gen/runtime"
    src = runtime / "pipelines_core/stages/base.py"
    code = src.read_text()
    needle = "                    result = self.forward(batch, server_args)"
    previous = """                    print("B1_STAGE ", self.__class__.__name__, torch.cuda.current_device(),
                          b1_a.elapsed_time(b1_b), flush=True)"""
    # stdout is shared by all ranks. print with multiple arguments can
    # interleave stage names, device IDs and durations at sub-line granularity.
    emit = """                    b1_hits = vars(__import__("sys")).pop("_b1_sol_steps", {})
                    b1_steps = ",".join(str(b1_hits.get(i, 0)) for i in range(16))
                    b1_line = f"B1_CUDA {self.__class__.__name__} {torch.cuda.current_device()} {b1_a.elapsed_time(b1_b):.9f} {b1_steps}"
                    __import__("os").write(1, b1_line.encode() + bytes([10]))"""
    if previous in code:
        src.write_text(code.replace(previous, emit))
    elif "B1_CUDA" not in code:
        assert code.count(needle) == 1
        code = code.replace(
            needle,
            """                    b1_a = torch.cuda.Event(enable_timing=True)
                    b1_b = torch.cuda.Event(enable_timing=True)
                    b1_a.record()
                    result = self.forward(batch, server_args)
                    b1_b.record()
                    b1_b.synchronize()\n"""
            + emit,
        )
        src.write_text(code)
    if P.get("trim_before_decode"):
        code = src.read_text()
        anchor = "                    b1_a.record()"
        if "B1_TRIM_DECODE" not in code:
            assert code.count(anchor) == 1
            # Keep all model tensors resident. Release only unused allocator
            # blocks before decode creates the separate VAE communication group.
            src.write_text(
                code.replace(
                    anchor,
                    anchor
                    + """
                    if self.__class__.__name__ == "Magi2BaseDecodingStage" and __import__("os").getenv("B1_TRIM_DECODE") == "1":
                        b1_before = torch.cuda.memory_reserved()
                        torch.cuda.empty_cache()
                        b1_trim = f"B1_RELEASE {torch.cuda.current_device()} {b1_before} {torch.cuda.memory_reserved()}"
                        __import__("os").write(1, b1_trim.encode() + bytes([10]))""",
                )
            )
    if P["sol"]:
        sol = runtime / "layers/attention/backends/magi2_sol_attn.py"
        code = sol.read_text()
        success = "    return apply_attention_sink_and_pad("
        if "_b1_sol_steps" not in code:
            assert code.count(success) == 1
            # Count only after all fallback and LSE checks have passed.
            code = code.replace(
                success,
                """    b1_hits = vars(__import__("sys")).setdefault("_b1_sol_steps", {})
    b1_hits[step] = b1_hits.get(step, 0) + 1
"""
                + success,
            )
            sol.write_text(code)


def launch():
    n = str(P["n"])
    env = os.environ.copy()
    if not P.get("trim_before_decode"):
        env.pop("B1_TRIM_DECODE", None)
    env["SGLANG_MAGI2_SM103_EP_OVERLAP"] = "1"
    if P["precision"] != "bf16":
        env["SGLANG_MAGI2_BASE_TIER"] = P["precision"]
    else:
        env.pop("SGLANG_MAGI2_BASE_TIER", None)
    args = [
        sys.executable,
        "-m",
        "sglang.multimodal_gen.runtime.entrypoints.cli.main",
        "serve",
        "--model-path",
        str(WORK / "ckpt"),
        "--num-gpus",
        n,
        "--ulysses-degree",
        n,
        "--tp-size",
        "1",
        "--attention-backend",
        "sol_attn" if P["sol"] else "fa",
        "--use-fsdp-inference",
        "false",
        "--warmup-mode",
        "off",
        "--disable-conditioning-cache",
        "--pin-cpu-memory",
        "false",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--component-residency",
        "all=component-offload",
        "text_encoder=layerwise-offload",
    ]
    if P["resident"] == 40:
        args.append("dit=resident")
    else:
        args += [
            "dit=layerwise-offload",
            "--dit-layerwise-resident-layers",
            str(P["resident"]),
            "--dit-layerwise-residency-policy",
            "strided",
            "--dit-layerwise-residency-lifetime",
            "permanent",
            "--dit-offload-prefetch-size",
            "1",
        ]
    if P["sol"]:
        args += [
            "--attention-backend-config",
            json.dumps(
                {
                    "tau": 1.0,
                    "dense_steps": P.get("dense_steps", 3),
                    "kv_splits": "auto",
                }
            ),
        ]
    if os.getenv("B1_GATE"):
        args += ["--master-port", str(PORT + 10), "--scheduler-port", str(PORT + 20)]
    return env, args


def payload(j):
    req = {
        "prompt": prompt(j),
        "seed": 42,
        "num_inference_steps": 16,
        "enable_cache_dit": bool(P["scm"]),
        "output_compression": 64,
        "quality": "high" if P["sol"] else "lossless",
        "guidance_scale": 1,
        "target": {
            "resolution": "720p",
            "aspect_ratio": "16:9",
            "fps": 25,
            "duration_seconds": j["seconds"],
        },
    }
    if P["scm"]:
        req["cache_dit_params"] = {"scm_preset": P["scm"]}
    return req


def api(path, body=None):
    r = urllib.request.Request(
        URL + path,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(r, timeout=120) as f:
            return json.load(f)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} {exc.read()[:1600]}") from exc


def generate(proc, body):
    req = api("/v1/videos", body)
    path = "/v1/videos/" + req["id"]
    deadline = clock() + 2400
    while clock() < deadline and proc.poll() is None:
        status = api(path)
        if status["status"] == "completed":
            return path + "/content"
        if status["status"] not in ("queued", "running", "in_progress", "processing"):
            raise RuntimeError(str(status)[:1600])
        time.sleep(0.1)
    raise RuntimeError(f"Timeout or server exit {proc.poll()}")


def markers(log):
    return {
        "scm": re.findall(
            r"SCM enabled: (\d+ compute steps, \d+ cache steps, policy=[a-z]+)", log
        ),
        "sol_active": re.findall(r"MAGI-2 Sol attention active on (\w+)", log),
        "sol_fallback": re.findall(r"MAGI-2 CUDA Sol-Attn fallback \((\w+)\)", log),
    }


def extract(log):
    times, evidence = sglang_stages(log)
    stages = defaultdict(dict)
    hits = {}
    for key, rank, ms, steps in re.findall(
        r"B1_CUDA (Magi2Base\w+Stage) (\d+) (\d+\.\d+) ([0-9,]+)", log
    ):
        assert rank not in stages[key]
        stages[key][rank] = float(ms) / 1000
        if key == "Magi2BaseDenoisingStage":
            hits[rank] = list(map(int, steps.split(",")))
    evidence.update(markers(log), stage_ranks=dict(stages), sol_by_step=hits)
    if P.get("trim_before_decode"):
        evidence["decode_reserved_bytes"] = {
            rank: [int(a), int(b)]
            for rank, a, b in re.findall(r"B1_RELEASE (\d+) (\d+) (\d+)", log)
        }
    return times, evidence


def paired_start(job, proc):
    """Barrier outside E2E; never send a lone request into a measured pair."""
    if not os.getenv("B1_GATE"):
        return
    folder = Path(os.environ["B1_GATE"])
    ready = folder / job
    own = int(os.environ["B1_SLOT"])
    ready.mkdir(exist_ok=True)
    (ready / str(own)).touch(exist_ok=False)
    deadline = clock() + 1200
    while not (ready / str(1 - own)).is_file():
        if (
            clock() >= deadline
            or proc.poll() is not None
            or (folder / "abort").exists()
        ):
            raise RuntimeError("Missing replica partner")
        time.sleep(0.02)


def main():
    import torch

    assert torch.backends.cudnn.version() >= 91500
    jobs = [j for j in CONFIG["jobs"] if j["id"] in os.environ["B1_JOBS"].split(",")]
    env, args = launch()
    instrument()
    save(
        OUT / "runs" / (RUN + ".env.json"),
        {
            **versions(),
            "torch": torch.__version__,
            "cudnn": torch.backends.cudnn.version(),
            "cuda": torch.version.cuda,
            "command": [v.replace(str(WORK), "$WORK") for v in args],
        },
    )
    event("loading", GROUP)
    logfile = OUT / "logs" / (RUN + ".log")
    p = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, close_fds=True)
    try:
        deadline = clock() + 2400
        while clock() < deadline and p.poll() is None:
            try:
                with urllib.request.urlopen(URL + "/health", timeout=3) as f:
                    if f.status == 200:
                        break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f"Server not ready, rc={p.poll()}")
        event("loaded", GROUP)
        warm = payload(jobs[0])
        warm.update(
            prompt="A bicycle mechanic turns a front wheel. Soft chain ticks.",
            seed=11,
            num_inference_steps=4,
            enable_cache_dit=False,
        )
        warm["target"]["duration_seconds"] = 5 if P["sol"] else 2
        warm.pop("cache_dit_params", None)
        start = clock()
        generate(p, warm)
        event("warmed", GROUP, elapsed=clock() - start, request=warm)
        for j in jobs:
            request = payload(j)
            paired_start(j["id"], p)
            event("timing", j["id"])
            start = clock()
            path = generate(p, request)
            end = clock()
            dest = WORK / "tmp" / (RUN + "_" + j["id"] + ".mp4")
            with urllib.request.urlopen(URL + path, timeout=120) as f:
                dest.write_bytes(f.read())
            log = logfile.read_text(errors="replace")
            stages, facts = extract(log.rsplit('B1 {"state": "timing"', 1)[-1])
            facts["resident"] = P["resident"]
            facts["session_markers"] = markers(log)
            record(
                j,
                start,
                end,
                dest,
                stages,
                facts,
                boundary="loopback POST to completed; no download",
            )
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
            p.wait(timeout=90)


if __name__ == "__main__":
    main()
