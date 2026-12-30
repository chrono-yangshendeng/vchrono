"""Single-node runner. Run only on a reserved, verified idle four-GPU allocation."""

import argparse
import csv
import fcntl
import gzip
import itertools
import json
import os
import re
import signal
import statistics
import string
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from experiment import ROOT, digest, launch, payload, plan, profile, server

LOCAL = Path("/data/vchrono_magi2")
BIN = LOCAL / "bin"
RAW = ROOT / "raw"
MEDIA = ROOT / "native"
LOG = ROOT / "logs"
URL = "http://127.0.0.1:32172"
clock = time.perf_counter


def utc():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def idle():
    for _ in range(45):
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
        if (
            len(rows) == 4
            and all(row.replace(" ", "") == "NVIDIAGB200,0,0" for row in rows)
            and not subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
            ).strip()
        ):
            print(utc(), "idle", rows, flush=True)
            return
        time.sleep(1)
    raise RuntimeError(f"Four idle GB200s required: {rows}")


class Meter:
    """NVML on the active ranks only. Samples are synchronized to a monotonic deadline."""

    def __init__(self, count):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        self.devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
        self.rows = []
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        nv = self.nv
        due = clock()
        try:
            while not self.stop.is_set():
                row = [clock()]
                for h in self.devices:
                    row.extend(
                        (
                            nv.nvmlDeviceGetMemoryInfo(h).used // 1048576,
                            nv.nvmlDeviceGetPowerUsage(h),
                            nv.nvmlDeviceGetUtilizationRates(h).gpu,
                        )
                    )
                self.rows.append(row)
                due += 0.1
                if clock() >= due:
                    due = clock() + 0.1
                self.stop.wait(max(0.0, due - clock()))
        except Exception as exc:  # noqa: BLE001 - export re-raises on the supervisor thread.
            self.error = exc

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.nv.nvmlShutdown()

    def export(self, name, start, end):
        if self.error:
            raise self.error
        samples = [r for r in self.rows if start <= r[0] <= end]
        gaps = [(b[0] - a[0]) * 1000 for a, b in itertools.pairwise(samples)]
        if len(samples) < 2:
            raise RuntimeError("No timed NVML trace")
        trace = RAW / (name + ".csv.gz")
        with gzip.open(trace, "wt") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["t_s"] + [f"g{i}_{u}" for i in range(len(self.devices)) for u in ("MiB", "mW", "util_pct")]
            )
            for r in samples:
                writer.writerow([round(r[0] - start, 6), *r[1:]])
        peaks = [max(r[1 + i * 3] for r in samples) / 1024 for i in range(len(self.devices))]
        power = [statistics.mean(r[2 + i * 3] for r in samples) / 1000 for i in range(len(self.devices))]
        return {
            "period_ms": 100,
            "samples": len(samples),
            "mean_gap_ms": statistics.mean(gaps),
            "max_gap_ms": max(gaps),
            "per_rank_peak_gib": peaks,
            "peak_gib": max(peaks),
            "per_rank_w": power,
            "mean_w": statistics.mean(power),
            "trace": trace.name,
            "trace_sha256": digest(trace.read_bytes()),
        }


def x264_settings(filename):
    """Read the actual rate-control SEI. Request parameters alone are insufficient."""
    with filename.open("rb") as fp:
        header = fp.read(1024 * 1024)
    sei = re.search(rb"x264 - core [\x20-\x7e]+?options: ([\x20-\x7e]+)", header)
    if not sei:
        raise ValueError(f"Missing encoder parameters: {filename.name}")
    opts = dict(re.findall(r"(\w+)=([^ ]+)", sei[1].decode("ascii")))
    return {"rc": opts["rc"], "crf": float(opts["crf"]), "bframes": int(opts["bframes"])}


def require_crf18(filename):
    opts = x264_settings(filename)
    if opts["rc"] != "crf" or opts["crf"] != 18:
        raise ValueError(f"Encoding mismatch: {filename.name} {opts}")
    return opts


def probe(filename, j):
    streams = json.loads(
        subprocess.check_output(
            [
                str(BIN / "ffprobe"),
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,nb_read_frames,duration,start_time,sample_rate,channels",
                "-of",
                "json",
                str(filename),
            ]
        )
    )["streams"]
    (v,) = [x for x in streams if x["codec_type"] == "video"]
    (a,) = [x for x in streams if x["codec_type"] == "audio"]
    assert int(v["nb_frames"]) == int(v["nb_read_frames"]) > 0
    assert int(a["nb_read_frames"]) > 0 and a["channels"] == 2
    assert int(a["sample_rate"]) == (32000 if j["model"] == "h3" else 44100)
    assert all(abs(float(s["duration"]) - j["seconds"]) < 0.31 for s in (a, v)), streams
    assert abs(float(v["duration"]) - float(a["duration"])) < 0.25
    return {
        "video": v,
        "audio": a,
        "bytes": filename.stat().st_size,
        "sha256": digest(filename.read_bytes()),
        "x264": require_crf18(filename),
    }


def record(j, meter, start, end, stamp, output, extra):
    key = j["id"]
    dest = MEDIA / (key + ".mp4")
    meta = probe(output, j)
    trace = meter.export(key, start, end)
    latency = end - start
    fps = int(meta["video"]["nb_read_frames"]) / latency
    rec = dict(
        **j,
        utc=stamp,
        config=profile(j["group"]),
        e2e_s=latency,
        fps=fps,
        per_gpu_fps=fps / len(meter.devices),
        streams=meta,
        nvml=trace,
        **extra,
    )
    output.replace(dest)
    save(RAW / (key + ".json"), rec)
    print(
        utc(),
        "saved",
        key,
        f"{latency:.3f}s {trace['peak_gib']:.3f} GiB {trace['mean_w']:.1f} W",
        meta["video"]["width"],
        meta["video"]["height"],
        meta["video"]["nb_frames"],
        flush=True,
    )


def complete(j):
    f = RAW / (j["id"] + ".json")
    mp4 = MEDIA / (j["id"] + ".mp4")
    if not f.exists() or not mp4.exists():
        return False
    r = json.loads(f.read_text())
    assert all(j[k] == r[k] for k in ("prompt_sha256", "image_sha256", "seed", "requested_short_edge"))
    assert r["config"] == profile(j["group"]) and digest(mp4.read_bytes()) == r["streams"]["sha256"]
    require_crf18(mp4)
    assert digest((RAW / r["nvml"]["trace"]).read_bytes()) == r["nvml"]["trace_sha256"]
    return True


def api(path, data=None, timeout=120):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(data).encode() if data else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:1800]}") from e


def generate(p, data):
    status = api("/v1/videos", data)
    path = "/v1/videos/" + status["id"]
    deadline = clock() + 2400
    while clock() < deadline and p.poll() is None:
        status = api(path)
        if status["status"] == "completed":
            return path + "/content"
        if status["status"] not in ("queued", "in_progress", "processing", "running"):
            raise RuntimeError(str(status)[:2200])
        time.sleep(0.1)
    raise RuntimeError(f"Timeout or server exit: {p.poll()}")


def run_sg(g, jobs, p, meter, begun):
    while clock() - begun < 1800 and p.poll() is None:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=4) as reply:
                if reply.status == 200:
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise RuntimeError(f"Server unhealthy, rc={p.poll()}")
    loaded = clock()
    print(utc(), g, "ready", round(loaded - begun, 1), flush=True)
    warm = payload(
        next(j for j in jobs if j["image"] is None) if any(not j["image"] for j in jobs) else jobs[0]
    )
    warm.update(
        prompt="A bicycle mechanic turns the front wheel on a sunlit stand. Soft chain ticks.",
        seed=11,
        enable_cache_dit=False,
    )
    for name in ("cache_dit_params", "conditions", "input_reference"):
        warm.pop(name, None)
    if g.startswith("H"):
        warm.update(
            seconds=5,
            task="t2va",
            target={"short_edge": 720, "aspect_ratio": "16:9", "duration_seconds": 5},
        )
    else:
        warm.update(
            num_inference_steps=4,
            target={
                "resolution": "720p",
                "fps": 25,
                "aspect_ratio": "16:9",
                "duration_seconds": 5 if g.startswith("MD") else 2,
            },
        )
    generate(p, warm)
    warm_end = clock()
    name = "init_" + g + "_" + str(int(time.time()))
    init = {
        "load_s": loaded - begun,
        "warm_s": warm_end - loaded,
        "warm": warm,
        "nvml": meter.export(name, begun, warm_end),
    }
    save(RAW / (name + ".json"), init)
    print(utc(), g, "warm", round(init["warm_s"], 2), flush=True)
    for j in jobs:
        req = payload(j)
        print(utc(), "timing", j["id"], flush=True)
        stamp, start = utc(), clock()
        path = generate(p, req)
        end = clock()
        out = MEDIA / (j["id"] + ".part.mp4")
        with urllib.request.urlopen(URL + path, timeout=120) as src:
            out.write_bytes(src.read())
        record(
            j,
            meter,
            start,
            end,
            stamp,
            out,
            {"initialization": name, "boundary": "POST to completed MP4; excludes download"},
        )


def stop_own(p):
    # The session was created by this process. Never select processes by name or GPU.
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(45)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(20)


def execute(g, jobs):
    idle()
    local = str(LOCAL)
    paths = {
        "LOCAL": local,
        "SG": "/tmp/vchrono/sg",
        "OM": "/tmp/vchrono/vllm_omni",
        "H3": str(Path(os.environ["VCHRONO_ROOT"]) / "models/MiniMax-H3"),
        "RUN": str(ROOT),
    }
    env = os.environ.copy()
    opts, args = launch(g)
    env.update({k: string.Template(v).substitute(paths) for k, v in opts.items()})
    env["PATH"] = f"{BIN}:{paths['OM' if g == 'M' else 'SG']}/bin:{env['PATH']}"
    env["EVAL_IDS"] = ",".join(j["id"] for j in jobs)
    cmd = [string.Template(arg).substitute(paths) for arg in args]
    print(utc(), "start", g, len(jobs), "cases", flush=True)
    meter = Meter(profile(g)["gpus"]) if g != "M" else None
    try:
        with (LOG / f"{g}.log").open("a") as out:
            begun = clock()
            p = subprocess.Popen(
                cmd,
                env=env,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            try:
                if g == "M":
                    if p.wait(timeout=14400):
                        raise RuntimeError(f"torchrun exited {p.returncode}")
                else:
                    run_sg(g, jobs, p, meter, begun)
            finally:
                stop_own(p)
    finally:
        if meter:
            meter.finish()
        idle()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "groups", nargs="+", choices=list(dict.fromkeys(server(j["group"]) for j in plan()))
    )
    parser.add_argument("--only", nargs="+", help="Exact job IDs")
    parser.add_argument("--continue-groups", action="store_true")
    parser.add_argument(
        "--queue", action="store_true", help="Wait for the current batch in this run directory"
    )
    args = parser.parse_args()
    for folder in (RAW, MEDIA, LOG):
        folder.mkdir(exist_ok=True)
    lock = (LOG / "allocation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX if args.queue else fcntl.LOCK_EX | fcntl.LOCK_NB)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    failures = []
    for g in args.groups:
        jobs = [
            j
            for j in plan()
            if server(j["group"]) == g and (not args.only or j["id"] in args.only) and not complete(j)
        ]
        # A 15 s allocation can consume all HBM. Preserve shorter paired cases first.
        jobs.sort(key=lambda j: (j["seconds"] == 15, j["requested_short_edge"] == 768))
        if not jobs:
            continue
        try:
            execute(g, jobs)
        except Exception:  # noqa: BLE001 - log the failed profile and exit nonzero after the queue.
            traceback.print_exc()
            failures.append(g)
            if not args.continue_groups:
                break
    print(utc(), "finished; failed groups:", failures, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
