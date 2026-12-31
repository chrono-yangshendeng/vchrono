"""Launch serial, isolated sessions on GPUs that have already been reserved."""

import argparse
import csv
import fcntl
import gzip
import itertools
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

import psutil
import pynvml as nv

from measure import CONFIG, HERE, OUT, RAW, WORK, clock, profile_for, save, sha, stamp


def check_idle(ids):
    devices = ",".join(map(str, ids))
    used = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            devices,
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            devices,
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    readings = [tuple(map(int, row.split(","))) for row in used.splitlines()]
    return (
        sorted(readings) == [(i, 0, 0) for i in sorted(ids)] and not processes.strip()
    )


class Trace:
    """Parent-owned sampler survives worker OOM. RSS sum may double-count file mappings."""

    def __init__(self, devices, name):
        self.handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in devices]
        self.samples = []
        self.stop = threading.Event()
        self.done = set()
        self.name = name
        self.start = clock()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.header = ["seconds", "rss_mib", "available_mib"] + [
            f"g{i}_{metric}"
            for i in range(len(devices))
            for metric in ("mib", "mw", "util")
        ]

    def loop(self):
        proc = psutil.Process()
        deadline = self.start
        children = []
        while not self.stop.is_set():
            t = clock()
            row = []
            for handle in self.handles:
                row.extend(
                    [
                        nv.nvmlDeviceGetMemoryInfo(handle).used // 1048576,
                        nv.nvmlDeviceGetPowerUsage(handle),
                        nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                    ]
                )
            if len(self.samples) % 10 == 0:
                children = proc.children(recursive=True)
            rss = 0
            for p in children:
                try:
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            self.samples.append(
                (
                    t,
                    round(rss / 1048576, 2),
                    psutil.virtual_memory().available // 1048576,
                    *row,
                )
            )
            deadline += 0.1
            if deadline < clock():
                deadline = clock() + 0.1
            self.stop.wait(max(0, deadline - clock()))

    def export(self, label, a, b):
        rows = [r for r in self.samples if a <= r[0] <= b]
        if not rows:
            return None
        path = RAW / (label + ".csv.gz")
        with gzip.open(path, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.header)
            for row in rows:
                w.writerow([round(row[0] - a, 6), *row[1:]])
        gaps = [(r[0] - l[0]) * 1000 for l, r in itertools.pairwise(rows)]
        peaks = [
            max(r[3 + 3 * i] for r in rows) / 1024 for i in range(len(self.handles))
        ]
        return {
            "trace": path.name,
            "sha256": sha(path.read_bytes()),
            "samples": len(rows),
            "mean_gap_ms": statistics.mean(gaps) if gaps else None,
            "max_gap_ms": max(gaps, default=None),
            "gaps_gt150": sum(g > 150 for g in gaps),
            "peak_gib": max(peaks),
            "by_gpu_gib": peaks,
            "rss_sum_peak_gib": max(r[1] for r in rows) / 1024,
            "available_min_gib": min(r[2] for r in rows) / 1024,
            "mean_w": statistics.mean(statistics.mean(r[4::3]) for r in rows) / 1000,
            "mean_util": statistics.mean(statistics.mean(r[5::3]) for r in rows),
        }

    def publish(self, jobs):
        for j in jobs:
            k = j["id"]
            if k in self.done:
                continue
            path = RAW / (k + ".json")
            if not path.is_file():
                continue
            entry = json.loads(path.read_text())
            assert entry["run"] == self.name
            entry["nvml"] = self.export(k, *entry["tick"])
            assert entry["nvml"]
            save(path, entry)
            self.done.add(k)
            print(
                stamp(),
                k,
                round(entry["e2e_s"], 3),
                round(entry["nvml"]["peak_gib"], 3),
                flush=True,
            )


def choices(group, selected):
    jobs = []
    for j in CONFIG["jobs"]:
        k = j["id"]
        if j["group"] != group or (selected and k not in selected):
            continue
        path = RAW / (k + ".json")
        if path.exists():
            old = json.loads(path.read_text())
            assert old["prompt_sha256"] == j["prompt_sha256"] and old["nvml"]
            assert old["streams"]["sha256"] == sha(
                (OUT / "native" / (k + ".mp4")).read_bytes()
            )
            assert old["nvml"]["sha256"] == sha(
                (RAW / old["nvml"]["trace"]).read_bytes()
            )
        else:
            jobs.append(j)
    return jobs


def execute(group, jobs, ids):
    profile = profile_for(group)
    previous = set()
    for job in jobs:
        if job.get("repeat_of") and job["repeat_of"] not in previous:
            raise ValueError(f"Missing in-process prime for {job['id']}")
        previous.add(job["id"])
    n = profile["n"]
    assert len(ids) == n and len(set(ids)) == n
    assert check_idle(ids), "reservation not idle"
    name = f"{group}_{time.time_ns()}"
    engine = profile["engine"]
    interpreter = (
        WORK
        / {"rba": "rba", "sglang": "sg", "omni": "vllm_omni"}[engine]
        / "bin/python"
    )
    sources = {
        "rba": [WORK / profile.get("port", "upstream")],
        "sglang": [WORK / "sol", WORK / "repos/sglang/python"],
        "omni": [WORK / "sol", WORK / "repos/vllm-omni"],
    }
    env = os.environ.copy()
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.update(
        B1_RUN=name,
        B1_GROUP=group,
        B1_JOBS=",".join(j["id"] for j in jobs),
        MAGI2_CKPT_ROOT=str(WORK / "ckpt"),
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(map(str, sources[engine])),
        PATH=f"{interpreter.parent}:{WORK}/bin:{env['PATH']}",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        NCCL_NVLS_ENABLE="0",
        NCCL_ALGO="^NVLS",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        FLASHINFER_WORKSPACE_BASE=str(WORK / "tmp/flashinfer"),
        TRITON_CACHE_DIR=str(WORK / "tmp" / engine),
        MAGI2_DISABLE_QUACK=os.getenv("MAGI2_DISABLE_QUACK", "1"),
    )
    if engine == "sglang":
        command = [str(interpreter), str(HERE / "sg.py")]
    else:
        command = [
            str(interpreter),
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={n}",
            str(HERE / "worker.py"),
        ]
    logfile = OUT / "logs" / (name + ".log")
    print(stamp(), "launch", name, env["B1_JOBS"], flush=True)
    trace = Trace(ids, name)
    info = {
        "run": name,
        "profile": profile,
        "started": stamp(),
        "jobs": [j["id"] for j in jobs],
        "cards": ids,
        "quack_disabled": env["MAGI2_DISABLE_QUACK"],
        "script_sha": {f.name: sha(f.read_bytes()) for f in HERE.glob("*.py")},
    }
    with logfile.open("xb") as log:
        child = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            stdin=subprocess.DEVNULL,
        )
        trace.thread.start()
        try:
            while child.poll() is None:
                trace.publish(jobs)
                if not trace.thread.is_alive():
                    raise RuntimeError("NVML sampler stopped")
                if clock() - trace.start > int(os.getenv("B1_TIMEOUT", "10800")):
                    raise TimeoutError(name)
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                # Only the process group created above.
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=120)
            trace.stop.set()
            trace.thread.join()
            trace.publish(jobs)
            ticks = OUT / "logs" / (name + ".events")
            events = (
                [json.loads(s) for s in ticks.read_text().splitlines()]
                if ticks.exists()
                else []
            )
            first = next((e["tick"] for e in events if e["state"] == "timing"), clock())
            info.update(
                events=events,
                exit=child.returncode,
                finished=stamp(),
                completed=sorted(trace.done),
                init=trace.export("init_" + name, trace.start, first),
            )
            if child.returncode and events and events[-1]["state"] == "timing":
                info["failed"] = trace.export(
                    "failed_" + name, events[-1]["tick"], clock()
                )
            consecutive = 0
            for _ in range(60):
                consecutive = consecutive + 1 if check_idle(ids) else 0
                if consecutive >= 2:
                    break
                threading.Event().wait(1)
            info["idle"] = consecutive >= 2
            save(OUT / "runs" / (name + ".json"), info)
            print(
                stamp(),
                "ended",
                name,
                child.returncode,
                "idle",
                info["idle"],
                flush=True,
            )
            if not info["idle"]:
                raise RuntimeError("GPUs not idle after worker exit")
    return child.returncode == 0 and len(trace.done) == len(jobs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=sorted(CONFIG["profiles"]))
    p.add_argument("--only", nargs="+", default=[])
    p.add_argument("--continue-groups", action="store_true")
    args = p.parse_args()
    if (
        not os.environ.get("B1_RESERVED")
        or os.environ["B1_RESERVED"] != os.environ["CUDA_VISIBLE_DEVICES"]
    ):
        raise SystemExit(
            "First reserve and re-read the exact visible devices; set B1_RESERVED to the verified list"
        )
    ids = [int(i) for i in os.environ["B1_RESERVED"].split(",")]
    assert all(CONFIG["profiles"][g]["n"] == len(ids) for g in args.groups)
    assert set(args.only) <= {
        j["id"] for j in CONFIG["jobs"] if j["group"] in args.groups
    }
    manifest = json.loads((WORK / "ckpt/manifest.json").read_text())
    assert {
        v["repo_id"]: v["revision"] for v in manifest.values() if isinstance(v, dict)
    } == CONFIG["checkpoints"]
    for d in ("native", "raw", "logs", "runs"):
        (OUT / d).mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        for i in sorted(ids):
            lock = stack.enter_context((WORK / f"g{i}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        nv.nvmlInit()
        stack.callback(nv.nvmlShutdown)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        failed = []
        for g in args.groups:
            jobs = choices(g, args.only)
            if jobs and not execute(g, jobs, ids):
                failed.append(g)
                if not args.continue_groups:
                    break
        if failed:
            raise SystemExit(f"Failed or incomplete: {failed}")


if __name__ == "__main__":
    main()
