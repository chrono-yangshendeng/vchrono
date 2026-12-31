"""One isolated process group at a time. Reservation is an external prerequisite."""

import argparse
import csv
import fcntl
import gzip
import os
import platform
import resource
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata

import psutil
import pynvml as nv

from experiment import (
    BF16,
    FP8,
    HERE,
    INPUTS,
    LIGHT,
    OUT,
    STOCK,
    UPSTREAM,
    WORK,
    digest,
    save,
)


def utc():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True).strip()


def check_idle():
    lines = smi(
        "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"
    )
    procs = smi("--query-compute-apps=pid", "--format=csv,noheader,nounits")
    rows = [[int(x) for x in row.split(",")] for row in lines.splitlines()]
    if rows != [[i, 0, 0] for i in range(8)] or procs:
        raise RuntimeError(f"Not idle: {rows}, compute processes: {bool(procs)}")
    return rows


def stable_idle():
    """Do not race deferred driver cleanup. Require two consecutive zero readings."""
    proof = None
    for i in range(61):
        try:
            rows = check_idle()
        except RuntimeError as exc:
            if i == 60 or "compute processes: True" in str(exc):
                raise
            proof = None
        else:
            if proof == rows:
                return rows
            proof = rows
        time.sleep(1)
    raise RuntimeError("No two consecutive idle readings")


def sample(handles, root, epoch):
    t = time.monotonic_ns()
    row = [t, (t - epoch) / 1e9]
    for handle in handles:
        row.extend(
            [
                nv.nvmlDeviceGetMemoryInfo(handle).used // 1048576,
                nv.nvmlDeviceGetPowerUsage(handle),
                nv.nvmlDeviceGetUtilizationRates(handle).gpu,
            ]
        )
    rss = 0
    for proc in [root, *root.children(recursive=True)]:
        try:
            rss += proc.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return row + [rss, psutil.virtual_memory().available]


def watch(proc, trace, log, n, timeout, fallback_stop):
    handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
    parent = psutil.Process(proc.pid)
    epoch = time.monotonic_ns()
    due = epoch
    reason = None
    fallback = None
    lines = 0
    with (
        gzip.open(trace, "xt", compresslevel=2, newline="") as fp,
        log.open("rb") as stream,
    ):
        write = csv.writer(fp).writerow
        write(
            [
                "mono_ns",
                "since_launch_s",
                *(f"g{i}_{k}" for i in range(n) for k in ("MiB", "mW", "util")),
                "tree_rss_bytes",
                "host_avail_bytes",
            ]
        )
        while proc.poll() is None:
            try:
                write(sample(handles, parent, epoch))
            except psutil.NoSuchProcess:
                break
            lines += 1
            if lines % 100 == 0:
                fp.flush()
            if (
                fallback_stop
                and fallback is None
                and b"Using the PyTorch reference attention" in stream.read()
            ):
                fallback = time.monotonic_ns()
            now = time.monotonic_ns()
            if fallback and now - fallback > 15e9:
                reason = "stopped after explicit reference fallback +15s; not a measured video"
                break
            if now - epoch > timeout * 1e9:
                reason = "session timeout"
                break
            due += 100_000_000
            if due <= now:
                due = now + 100_000_000
            time.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
    return reason, lines


def finish(proc):
    """Only the private child session created by this invocation."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=45)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    return stable_idle()


def launch(tag, args):
    n = args.cards
    name = f"{tag}_{time.time_ns()}"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(map(str, range(n))),
        B2_RUN=name,
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        TORCHINDUCTOR_COMPILE_THREADS="4",
        NCCL_NVLS_ENABLE="0",
        NCCL_ALGO="^NVLS",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        DTYPE="BF16",
        SENSITIVE_LAYER_DTYPE="None",
        PROFILING_DEBUG_LEVEL="2" if args.stock else "0",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(LIGHT), str(HERE), str(WORK / "sage"), env.get("PYTHONPATH", "")]
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={n}",
    ]
    cfg = None
    if args.stock:
        assert n == 8
        cfg = LIGHT / "configs/magi2" / STOCK[tag]
        model = BF16 if tag in ("BF", "RB", "RES") else FP8
        if tag == "PG":
            # Execute the checked-in shell entry with its original prompt and switches.
            env["MODEL_PATH"] = str(model)
            cmd = [
                "bash",
                str(LIGHT / "scripts/magi2/run_magi2_t2av_8gpu_progressive.sh"),
            ]
        else:
            cmd += [
                "-m",
                "lightx2v.infer",
                "--model_cls",
                "magi2",
                "--task",
                "t2av",
                "--model_path",
                str(model),
                "--config_json",
                str(cfg),
                "--prompt_file",
                str(INPUTS / "P02_5s.magi.md"),
                "--seconds",
                "5",
                "--resolution",
                "720p",
                "--aspect_ratio",
                "16:9",
                "--fps",
                "25",
                "--seed",
                "42",
                "--save_result_path",
                str(OUT / "pilot" / f"{name}.mp4"),
            ]
    elif args.probe:
        cmd += [str(HERE / "probe.py"), tag]
    else:
        cmd += [str(HERE / "worker.py"), tag, str(args.resident), *args.select]
        if args.extra:
            env["B2_LONG"] = "1"
    log = OUT / "logs" / f"{name}.log"
    trace = OUT / "traces" / f"{name}.csv.gz"
    record = {
        "run": name,
        "kind": "stock" if args.stock else "probe" if args.probe else "adapted",
        "group": tag,
        "n": n,
        "start": utc(),
        "commit": UPSTREAM,
        "idle_before": stable_idle(),
        "preset": STOCK[tag] if cfg else None,
        "config_sha": digest(cfg) if cfg else None,
    }
    dest = OUT / "runs" / f"{name}.json"
    save(dest, record)
    print(record["start"], "start", name, flush=True)
    with log.open("xb") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=LIGHT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        try:
            record["abort"], record["samples"] = watch(
                proc, trace, log, n, args.timeout, args.stock
            )
        finally:
            record["idle_after"] = finish(proc)
            record.update(end=utc(), exit_code=proc.returncode, trace_sha=digest(trace))
            save(dest, record)
    print(utc(), "end", name, proc.returncode, record.get("abort"), flush=True)
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--stock", nargs="+", choices=list(STOCK))
    modes.add_argument("--probe", nargs="+")
    modes.add_argument("--groups", nargs="+")
    ap.add_argument("--cards", type=int, choices=[4, 8], default=8)
    ap.add_argument("--resident", type=int, default=40)
    ap.add_argument("--select", nargs="*", default=[])
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--timeout", type=int, default=21600)
    ap.add_argument("--keep-going", action="store_true")
    args = ap.parse_args()
    if os.getenv("B2_RESERVED") != "0,1,2,3,4,5,6,7":
        raise SystemExit("External registration and idle checks required")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for kind in ("logs", "traces", "runs", "native", "raw", "pilot", "config", "tests"):
        (OUT / kind).mkdir(parents=True, exist_ok=True)
    lock = (WORK / "b2.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    nv.nvmlInit()
    try:
        if not (OUT / "machine.json").exists():
            packages = {d.name: d.version for d in metadata.distributions() if d.name}
            save(
                OUT / "machine.json",
                {
                    "cpu": platform.machine(),
                    "cores": os.cpu_count(),
                    "memory": psutil.virtual_memory().total,
                    "python": platform.python_version(),
                    "packages": packages,
                    "gpu": smi(
                        "--query-gpu=index,name,memory.total,compute_cap,driver_version,power.limit",
                        "--format=csv",
                    ).splitlines(),
                    "toolkit": subprocess.check_output(
                        ["nvcc", "--version"], text=True
                    ).splitlines()[-2],
                    "ffprobe": subprocess.check_output(
                        ["ffprobe", "-version"], text=True
                    ).splitlines()[0],
                },
            )
        for group in args.stock or args.probe or args.groups:
            result = launch(group, args)
            if result and not (args.keep_going or args.stock or args.probe):
                raise SystemExit(result)
    finally:
        nv.nvmlShutdown()
        lock.close()


if __name__ == "__main__":
    main()
