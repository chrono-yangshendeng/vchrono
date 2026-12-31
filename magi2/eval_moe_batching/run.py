"""Supervise four dedicated GB200 workers. No device reset, no name-based cleanup.

The outer process owns only its children. A failure of one EP rank invalidates
the whole group. After a real OOM, restart the replica and probe the integer gap
to the largest completed, re-tested B. Never convert unattempted sizes into OOMs.
"""

import argparse
import csv
import fcntl
import gzip
import itertools
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from check_env import HERE, LOCAL, SG, SOL_SHA, save, sha

SCENES = ((540, 10), (720, 5), (720, 10))
ORDER = ("P02", "P01", "P04", "P07", "P03", "P05", "P06", "P08")
clock = time.perf_counter


def job(
    tier,
    scene,
    b,
    sol=False,
    s5=False,
    repeat=0,
    *,
    kind="test",
    prompts=None,
    kv=False,
    steps=16,
    suffix="",
    latents=False,
    stable=False,
):
    res, sec = scene
    prompts = list(prompts or ORDER[:b])
    assert len(set(prompts)) == len(prompts) == b
    tag = f"{tier}_{res}p{sec}_{'sol' if sol else 'fa'}_{'s5' if s5 else 'off'}"
    if kv:
        tag += "_lean"
    if stable:
        tag += "_stable"
    ident = f"{kind}_{tag}_b{b}_r{repeat}{suffix}"
    return {
        "id": ident,
        "dir": f"raw/{ident}",
        "kind": kind,
        "group": tag,
        "res": res,
        "seconds": sec,
        "precision": tier,
        "sol": sol,
        "s5": s5,
        "kv": kv,
        "steps": steps,
        "b": b,
        "prompts": prompts,
        "repeat": repeat,
        "latents": latents,
        "stable": stable,
    }


def quality(stable=False):
    scene = SCENES[0]
    for p in ORDER[:4]:
        yield job(
            "mixed", scene, 1, kind="solo", prompts=[p], suffix="_" + p, latents=True, stable=stable
        )
    for b in (2, 4):
        yield job("mixed", scene, b, kind="packed", latents=True, stable=stable)
        yield job("mixed", scene, b, kind="perturb", latents=True, stable=stable)
    # Exercise both the sparse and cached-KV boundary in a counterfactual too.
    for kind in ("packed", "perturb"):
        yield job("mixed", scene, 2, True, True, kind=kind, latents=True, stable=stable)


def matrix(tier, kv=False):
    scenes = SCENES[2:] if kv else SCENES
    modes = [(True, True)] if kv else [(False, False), (True, False), (False, True), (True, True)]
    if not kv:
        for scene, sol in itertools.product(scenes, (False, True)):
            yield job(tier, scene, 1, sol, kind="profile")
    for b in (1, 2, 4, 8):
        for scene, (sol, s5), repeat in itertools.product(scenes, modes, range(2)):
            yield job(tier, scene, b, sol, s5, repeat, kv=kv)


def plan(args, slot):
    if args.plan == "pilot":
        yield job("mixed", SCENES[0], 2, kind="native", steps=2)
        yield job("mixed", SCENES[0], 2, kind="smoke", steps=4)
        yield job("mixed", SCENES[0], 1, kind="profile")
    elif args.plan == "full":
        yield from quality()
        yield from matrix("mixed")
        yield from matrix("mixed", True)
        yield from matrix("fp8")
    elif args.plan == "quality":
        yield from quality()
    elif args.plan == "stable":
        yield from quality(stable=True)
    elif args.plan == "replay":
        for scene, sol in itertools.product(SCENES, (False, True)):
            yield job(args.tier, scene, 1, sol, kind="replay")
    elif args.plan in ("matrix", "lean"):
        yield from matrix(args.tier, args.plan == "lean")
    elif args.plan == "dp":
        # Both replicas start at the same shared barrier. A wave is a burst of
        # 8–16 outstanding requests queued at once, not summed serial rates.
        for wave in range(args.waves):
            for batch in range((4 + args.batch - 1) // args.batch):
                offset = (slot * 4 + batch * args.batch) % len(ORDER)
                prompts = (ORDER + ORDER)[offset : offset + args.batch]
                pair = f"{args.pair}_wave{wave}"
                j = job(
                    args.tier,
                    (720, args.seconds),
                    args.batch,
                    args.sol,
                    args.s5,
                    batch,
                    kind="dp",
                    prompts=prompts,
                    suffix=f"_{pair}_slot{slot}",
                )
                j.update(wave=pair, slot=slot, salt=1000 * (1 + slot + 2 * wave))
                if batch == 0:
                    j["pair"] = pair
                yield j


def load(path):
    return json.loads(path.read_text())


def idle(seconds=50):
    for _ in range(seconds):
        rows = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            .strip()
            .splitlines()
        )
        pids = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        if len(rows) == 4 and all(x.replace(" ", "") == "NVIDIAGB200,0,0" for x in rows) and not pids:
            print("IDLE", rows, "compute=0", flush=True)
            return
        time.sleep(1)
    raise RuntimeError(f"Need four idle GB200s; observed {rows} compute={bool(pids)}")


class Meter:
    """Monotonic NVML samples and summed resident host bytes of this process tree."""

    def __init__(self):
        import psutil
        import pynvml

        self.nv = nv = pynvml
        self.proc = psutil.Process()
        nv.nvmlInit()
        self.cards = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(4)]
        self.rows = []
        self.exc = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        import psutil

        nv = self.nv
        due = clock()
        try:
            while not self.stop.is_set():
                row = [clock()]
                for h in self.cards:
                    row += [
                        nv.nvmlDeviceGetMemoryInfo(h).used,
                        nv.nvmlDeviceGetPowerUsage(h),
                        nv.nvmlDeviceGetUtilizationRates(h).gpu,
                    ]
                rss = self.proc.memory_info().rss
                for proc in self.proc.children(recursive=True):
                    try:
                        rss += proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                self.rows.append([*row, rss])
                due += 0.1
                if due < clock():
                    due = clock() + 0.1
                self.stop.wait(max(0.0, due - clock()))
        except Exception as exc:  # noqa: BLE001 - the supervisor re-raises sampling failures.
            self.exc = exc

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.nv.nvmlShutdown()

    def export(self, folder, start, end):
        if self.exc:
            raise self.exc
        samples = [r for r in self.rows if start <= r[0] <= end]
        dst = folder / "nvml.csv.gz"
        with gzip.open(dst, "wt") as f:
            w = csv.writer(f)
            w.writerow(
                ["t_s"] + [f"g{i}_{k}" for i in range(4) for k in ("bytes", "mW", "util")] + ["rss_bytes"]
            )
            for row in samples:
                w.writerow([round(row[0] - start, 7), *row[1:]])
        if len(samples) < 2:
            save(folder / "meter.json", {"samples": len(samples), "incomplete": True})
            return
        gaps = [(b[0] - a[0]) * 1000 for a, b in itertools.pairwise(samples)]
        peak = [max(r[1 + 3 * i] for r in samples) / 2**30 for i in range(4)]
        power = [statistics.mean(r[2 + 3 * i] for r in samples) / 1000 for i in range(4)]
        # Rectangle integral on actual timestamps; endpoint holds, no gap filling.
        joules = sum((b[0] - a[0]) * sum(a[2:12:3]) / 1000 for a, b in itertools.pairwise(samples))
        joules += (
            (samples[0][0] - start) * sum(samples[0][2:12:3])
            + (end - samples[-1][0]) * sum(samples[-1][2:12:3])
        ) / 1000
        save(
            folder / "meter.json",
            {
                "samples": len(samples),
                "interval_ms": 100,
                "max_gap_ms": max(gaps),
                "mean_gap_ms": statistics.mean(gaps),
                "peak_gib": peak,
                "power_w": power,
                "gpu_j": joules,
                "rss_gib": max(r[-1] for r in samples) / 2**30,
                "sha256": sha(dst),
            },
        )


def outputs(root, meter, jobs):
    for j in jobs:
        d = root / j["dir"]
        if (d / "meter.json").is_file() or not (d / "begin.json").is_file():
            continue
        if (d / "end.json").is_file():
            end = load(d / "end.json")["end"]
        elif (d / "failed.json").is_file():
            end = load(d / "failed.json")["end"]
        else:
            continue
        meter.export(d, load(d / "begin.json")["start"], end)


def supervise(root, jobs, tier, kv, slot):
    idle()
    session = datetime.now(UTC).strftime(f"{tier}_s{slot}_%Y%m%d_%H%M%S")
    warm = job(tier, (540, 10), 1, steps=4, kind="warm", suffix="_" + session)
    warm["dir"] = "warm/" + session
    queue = [warm] + jobs
    env = dict(os.environ)
    env.update(
        C_SESSION=session,
        NCCL_ALGO="^NVLS",
        NCCL_NVLS_ENABLE="0",
        SGLANG_MAGI2_BASE_TIER="nvfp4_cost" if tier == "mixed" else "fp8_experts_fast",
        SGLANG_MAGI2_SM103_EP_OVERLAP="1",
        SGLANG_MAGI2_ASYM_KV_OFFLOAD="always" if kv else "off",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        TOKENIZERS_PARALLELISM="false",
        TRITON_CACHE_DIR=str(LOCAL / "tmp/triton"),
        FLASHINFER_WORKSPACE_BASE=str(LOCAL / "tmp/flashinfer"),
        PYTHONPATH=f"{LOCAL}/sol_attn_lse:{LOCAL}/repos/sglang/python",
        PATH=f"{LOCAL}/bin:{Path(sys.executable).parent}:" + env["PATH"],
        OMP_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    planfile = root / "sessions" / (session + ".plan.json")
    save(
        planfile,
        {
            "precision": tier,
            "kv": kv,
            "port": port,
            "jobs": queue,
            "source": {p.name: sha(p) for p in HERE.glob("*.py")},
        },
    )
    children = []
    meter = Meter()
    failure = None
    print("START", session, len(queue), "with warmup", flush=True)
    try:
        for rank in range(4):
            with (root / "logs" / f"{session}_r{rank}.log").open("x") as log:
                children.append(
                    subprocess.Popen(
                        [sys.executable, "-u", str(HERE / "worker.py"), str(planfile)],
                        env=dict(env, C_RANK=str(rank)),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        close_fds=True,
                        start_new_session=True,
                    )
                )
        index = 0
        deadline = clock() + 3000
        while any(p.poll() is None for p in children):
            if meter.exc:
                raise meter.exc
            while index < len(queue) and (root / queue[index]["dir"] / "complete.json").exists():
                row = queue[index]
                d = root / row["dir"]
                outputs(root, meter, [row])
                print("DONE", row["id"], round(load(d / "end.json")["wall_s"], 3), flush=True)
                index += 1
                deadline = clock() + 3000
            if any(p.returncode not in (None, 0) for p in children):
                break
            if clock() > deadline:
                raise TimeoutError(f"Session stopped progressing at index {index}")
            time.sleep(0.5)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=25)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        meter.finish()
        for row in queue:
            d = root / row["dir"]
            if (d / "complete.json").is_file():
                continue
            errors = [load(f) for f in d.glob("error-r*.json")]
            if not (d / "begin.json").is_file() or row == warm:
                break
            oom = any(x["oom"] for x in errors)
            failure = {
                "oom": oom,
                "errors": errors,
                "job": row,
                "session": session,
                "end": min((x["end"] for x in errors), default=clock()),
            }
            save(d / "failed.json", failure)
            print("FAIL", row["id"], "OOM" if oom else "ERROR", flush=True)
            break
        outputs(root, meter, queue)
        idle()
    if all(p.returncode == 0 for p in children) and all(
        (root / j["dir"] / "complete.json").is_file() for j in queue
    ):
        return
    if not failure or not failure["oom"]:
        raise RuntimeError(f"{session}: non-OOM failure; inspect rank logs")


def pending(root, requested):
    """Probe all requested sizes until an OOM, then every smaller integer not yet run."""
    rows = []
    limits = {}
    by_group = {}
    for j in requested:
        if j["kind"] == "test":
            by_group[j["group"]] = j
    for tag in by_group:
        for path in (root / "raw").glob(f"test_{tag}_b*_r*/failed.json"):
            failure = load(path)
            if failure["oom"]:
                limits[tag] = min(limits.get(tag, 99), failure["job"]["b"])
    for j in requested:
        if j["kind"] == "test" and j["b"] >= limits.get(j["group"], 99):
            continue
        rows.append(j)
    for tag, bound in limits.items():
        x = by_group[tag]
        for b in range(bound - 1, 0, -1):
            for repeat in (0, 1):
                j = job(
                    x["precision"], (x["res"], x["seconds"]), b, x["sol"], x["s5"], repeat, kv=x["kv"]
                )
                if (root / j["dir"] / "complete.json").is_file() and repeat == 1:
                    break
                rows.append(j)
            else:
                continue
            break
    result = {}
    for j in rows:
        d = root / j["dir"]
        if (d / "complete.json").is_file():
            if not (d / "meter.json").is_file():
                raise RuntimeError(f"Incomplete telemetry: {j['id']}")
            continue
        if (d / "failed.json").is_file():
            if load(d / "failed.json")["oom"]:
                continue
            raise RuntimeError(f"Previous non-OOM failure: {j['id']}")
        if (d / "begin.json").exists():
            raise RuntimeError(f"Interrupted artifact: {j['id']}")
        result[j["id"]] = j
    return list(result.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "plan", choices=["pilot", "full", "quality", "stable", "replay", "matrix", "lean", "dp"]
    )
    parser.add_argument("--tier", choices=["mixed", "fp8"], default="mixed")
    parser.add_argument("--filter", help="Exact comma-separated run IDs")
    parser.add_argument("--retry-error", help="One failed non-OOM ID to preserve separately and retry")
    parser.add_argument(
        "--confirmed",
        action="store_true",
        help="After verifying the four registration rows and physical idleness",
    )
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--waves", type=int, default=1)
    parser.add_argument("--pair", default="pair")
    parser.add_argument("--seconds", type=int, choices=(5, 10), default=5)
    parser.add_argument("--s5", action="store_true")
    parser.add_argument("--sol", action="store_true")
    args = parser.parse_args()
    slot = int(os.getenv("TRACK_SLOT", "0"))
    assert args.pair.isalnum() and slot in (0, 1) and (not slot or args.plan == "dp")
    requested = list(plan(args, slot))
    if args.filter:
        keys = set(args.filter.split(","))
        requested = [j for j in requested if j["id"] in keys]
        assert {j["id"] for j in requested} == keys
    if not args.confirmed:
        print(json.dumps(requested, indent=2))
        return
    root = Path(os.environ["TRACK_C"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert (root / f"ready{slot}.json").exists()
    assert sha(LOCAL / "sol_attn_lse/sol_attn/interface.py") == SOL_SHA
    assert (
        subprocess.check_output(
            ["git", "-C", str(LOCAL / "repos/sglang"), "rev-parse", "HEAD"], text=True
        ).strip()
        == SG
    )
    for subdir in ("logs", "sessions", "raw", "warm"):
        (root / subdir).mkdir(exist_ok=True)
    lock = (root / f"slot{slot}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.retry_error:
        (retry,) = [j for j in requested if j["id"] == args.retry_error]
        d = root / retry["dir"]
        assert not (d / "complete.json").exists() and not load(d / "failed.json")["oom"]
        dest = root / "excluded" / f"{retry['id']}_{time.time_ns()}"
        dest.parent.mkdir(exist_ok=True)
        d.rename(dest)

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    while remaining := pending(root, requested):
        first = remaining[0]
        group = [j for j in remaining if (j["precision"], j["kv"]) == (first["precision"], first["kv"])]
        supervise(root, group, first["precision"], first["kv"], slot)
        if args.plan == "dp" and any((root / j["dir"] / "failed.json").exists() for j in remaining):
            (root / "pairs/aborted").touch()
            raise RuntimeError("Concurrent run failed")
    print("FINISHED", args.plan, slot, flush=True)


if __name__ == "__main__":
    main()
