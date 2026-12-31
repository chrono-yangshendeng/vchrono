"""B2 one-rank client. The local H.264/AAC write is timed; verification and replication aren't."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from fractions import Fraction

import torch
import torch.distributed as dist

from experiment import (
    BF16,
    FP8,
    INPUTS,
    LIGHT,
    OUT,
    WORK,
    digest,
    jobs,
    profile,
    prompt,
    save,
)

RUN = os.environ["B2_RUN"]
RANK = int(os.environ["RANK"])
N = int(os.environ["WORLD_SIZE"])


def verify(path, spec):
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,codec_name,nb_read_frames,avg_frame_rate,start_time,width,height,pix_fmt,duration,sample_rate,channels",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    assert len(streams) == 2
    video, audio = [
        next(s for s in streams if s["codec_type"] == k) for k in ("video", "audio")
    ]
    rate = spec["fps"]
    tail = int(rate == 25)
    frames = max(0, math.ceil((spec["sec"] * rate - 1 - tail) / 4)) * 4 + 1 + tail
    assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
    assert (
        Fraction(video["avg_frame_rate"]) == rate
        and int(video["nb_read_frames"]) == frames
    )
    assert (video["width"], video["height"]) == (
        (1280, 720) if spec["target"] == 720 else (896, 512)
    )
    assert (
        int(audio["sample_rate"]) == 44100
        and audio["channels"] == 2
        and int(audio["nb_read_frames"]) > 0
    )
    assert abs(float(audio["duration"]) - frames / rate) < 0.1
    with path.open("rb") as f:
        crf = re.search(rb"\bcrf=(\d+(?:\.\d+)?)", f.read(1 << 20))
    assert crf and float(crf[1]) == 18
    return {
        "video": video,
        "audio": audio,
        "sha256": digest(path),
        "bytes": path.stat().st_size,
        "crf": float(crf[1]),
    }


def fence():
    torch.cuda.synchronize()
    return time.monotonic_ns()


class Clock:
    def __init__(self, runner):
        self.reset()
        denoise, generate = runner._denoise, runner._run_generation
        prepare, update = runner.scheduler.prepare_step, runner.scheduler.step
        infer = runner.model.infer

        def phase(*args, **kwargs):
            start = fence()
            result = denoise(*args, **kwargs)
            self.spans.append([start, fence()])
            return result

        def generation(*args, **kwargs):
            result = generate(*args, **kwargs)
            self.decoded = fence()
            return result

        def start_step(*args, **kwargs):
            self.start = fence()
            return prepare(*args, **kwargs)

        def end_step(*args, **kwargs):
            result = update(*args, **kwargs)
            self.steps.append((fence() - self.start) / 1e9)
            return result

        def pack(*args, **kwargs):
            seq = kwargs["seq"]
            self.segments[seq.valid] = list(seq.segment_lengths)
            return infer(*args, **kwargs)

        runner._denoise, runner._run_generation = phase, generation
        runner.scheduler.prepare_step, runner.scheduler.step = start_step, end_step
        runner.model.infer = pack

    def reset(self):
        self.spans, self.steps, self.segments = [], [], {}
        self.decoded = self.start = None

    def record(self, a, b):
        enc = self.spans[0][0] - a
        den = sum(t - s for s, t in self.spans)
        mid = self.spans[-1][1] - self.spans[0][0] - den
        dec = self.decoded - self.spans[-1][1]
        mux = b - self.decoded
        assert (
            min(enc, den, mid, dec, mux) >= 0 and enc + den + mid + dec + mux == b - a
        )
        return {
            "rank": RANK,
            "start_ns": a,
            "end_ns": b,
            "time_s": (b - a) / 1e9,
            "encode_s": enc / 1e9,
            "denoise_s": den / 1e9,
            "bridge_s": mid / 1e9,
            "decode_s": dec / 1e9,
            "mux_s": mux / 1e9,
            "steps_s": self.steps,
            "phases_ns": self.spans,
            "lengths": self.segments,
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        }


def workload(group, select):
    extra = "B2_LONG" in os.environ
    plan = list(jobs(group, N, extra))
    # Keep the 15 s capacity boundary after the paired quality panel.
    plan.sort(key=lambda job: job["sec"] >= 15)
    if "ref" in select:
        base = next(x for x in jobs(group, N) if x["scene"] == "P11" and x["sec"] == 5)
        plan = [dict(base, role="reference", id=base["id"] + "_reference", task="t2av")]
    elif select:
        plan = [
            j
            for j in plan
            if j["id"] in select
            or j["role"] in select
            or f"{j['scene']}_{j['sec']}s_{j['target']}" in select
        ]
    assert plan
    pending = []
    if RANK == 0:
        for job in plan:
            key = job["id"]
            saved = OUT / "raw" / (key + ".json")
            if saved.exists():
                data = json.loads(saved.read_text())
                assert (
                    digest(OUT / "native" / (key + ".mp4")) == data["streams"]["sha256"]
                )
                continue
            if job["role"] == "repeat" and (
                not pending or pending[-1]["id"] != job["reference"]
            ):
                job["reference"] += "_prime_" + RUN
                pending.append(
                    dict(job, role="prime", reference=None, id=job["reference"])
                )
            pending.append(job)
    buf = [pending]
    dist.broadcast_object_list(buf, src=0)
    return buf[0]


def generate(runner, clock, spec):
    import sm100

    key = spec["id"]
    local = WORK / f"{RUN}_{key}.mp4"
    text = (
        prompt(spec["scene"], spec["sec"])
        if spec["role"] != "warmup"
        else "A wave breaking on a sandy shore at sunset."
    )
    req = {
        "prompt": text,
        "task": spec["task"],
        "seconds": float(spec["sec"]),
        "resolution": f"{spec['target']}p",
        "aspect_ratio": "16:9",
        "fps": spec["fps"],
        "seed": spec["seed"],
        "save_result_path": str(local),
        "infer_steps": spec["steps"],
        "progressive_resolution": spec["progressive"],
        "generate_audio": True,
    }
    if spec["task"] == "i2av" or spec["role"] == "reference":
        image = INPUTS / (spec["scene"] + ".png")
        spec["image_sha256"] = digest(image)
        if spec["role"] == "reference":
            req["reference_groups"] = [{"image_path": str(image)}]
        else:
            req["image_path"] = str(image)
    info = runner.prepare_request(req)
    clock.reset()
    sm100.reset()
    torch.cuda.reset_peak_memory_stats()
    if RANK == 0:
        print("[B2] starting", key, flush=True)
    dist.barrier()
    a = fence()
    runner.run_request(info)
    b = fence()
    rank = clock.record(a, b)
    rank.update(sm100.evidence())
    count = spec["steps"] + 4 * int(spec["progressive"])
    assert len(clock.steps) == count
    assert (
        sum(rank["calls"].get(k, 0) for k in ("fa4", "dense", "sparse")) == count * 40
    )
    records = [None] * N
    dist.all_gather_object(records, rank)
    if RANK == 0:
        native = OUT / "native" / (key + ".mp4")
        assert not native.exists(), key
        tmp = OUT / "pilot" / f"{RUN}_{key}.mp4"
        shutil.copyfile(local, tmp)
        streams = verify(local, spec)
        assert digest(tmp) == streams["sha256"]
        tmp.replace(native)
        data = dict(
            **spec,
            run=RUN,
            prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
            ranks=records,
            streams=streams,
            runner_stages=runner.last_stage_seconds,
        )
        save(OUT / "raw" / (key + ".json"), data)
        print(
            "[B2] saved",
            key,
            round(rank["time_s"], 3),
            "s",
            streams["sha256"][:14],
            flush=True,
        )
    dist.barrier()


def main(group, resident, *select):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from lightx2v.models.networks.magi2 import kernels
    from lightx2v.models.runners.config import build_startup_config
    from lightx2v.models.runners.runner_factory import build_runner
    from lightx2v.utils.parallel import init_parallel
    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    import sm100

    if (
        torch.cuda.get_device_capability() != (10, 0)
        or not (LIGHT / "patch.json").is_file()
    ):
        raise RuntimeError("B2 worker requires the separate SM100 tree")
    conf = profile(group, N, int(resident))
    cfg = build_startup_config(
        dict(
            conf,
            model_cls="magi2",
            task="t2av",
            model_path=str(BF16 if group == "B" else FP8),
        )
    )
    PLATFORM_DEVICE_REGISTER["cuda"].init_parallel_env()
    init_parallel(cfg)
    pending = workload(group, select)
    if not pending:
        dist.destroy_process_group()
        return
    original = kernels._ranked_projections

    def counted(a, a_scale, w13, *args, **kwargs):
        sm100.stats["experts_" + str(w13.dtype)] += 1
        return original(a, a_scale, w13, *args, **kwargs)

    kernels._ranked_projections = counted
    t = fence()
    runner = build_runner(cfg)
    dist.barrier()
    loaded = fence()
    blocks = sorted(runner.model.resident_block_indices)
    assert len(blocks) == int(resident)
    if RANK == 0:
        save(
            OUT / "config" / (RUN + ".json"),
            {
                "group": group,
                "cards": N,
                "config": conf,
                "resident": blocks,
                "load_s": (loaded - t) / 1e9,
                "requests": pending,
                "changes": json.loads((LIGHT / "patch.json").read_text()),
            },
        )
    clock = Clock(runner)
    try:
        warmup = dict(
            pending[0],
            id=RUN + "_warmup",
            role="warmup",
            task="t2av",
            scene="warmup",
            sec=2,
            target=720,
            fps=25.0,
            seed=11,
            steps=2,
            progressive=False,
            reference=None,
        )
        generate(runner, clock, warmup)
        for spec in pending:
            generate(runner, clock, spec)
    finally:
        runner.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(*sys.argv[1:])
