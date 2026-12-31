"""B1 request boundary, media checks and artifacts. Inference runs in a child."""

import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from fractions import Fraction
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "matrix.json").read_text())
WORK = Path(os.environ.get("WORK", HERE))
OUT = Path(os.environ.get("OUT", HERE))
RAW = OUT / "raw"
RUN = os.environ.get("B1_RUN", "")
clock = time.monotonic


def profile_for(group):
    profile = CONFIG["profiles"][group]
    if group in ("SU", "S4B") and os.getenv("B1_TRIM_DECODE") == "1":
        profile = {**profile, "trim_before_decode": True}
    if group in ("SF", "SU", "S4B") and os.getenv("B1_SG_KEEP"):
        keep = int(os.environ["B1_SG_KEEP"])
        assert keep in (32, 36, 38)
        return {**profile, "resident": keep}
    if group in ("O", "OS") and os.getenv("B1_FI_TILE"):
        tokens = int(os.environ["B1_FI_TILE"])
        assert tokens == 114688 and profile["precision"] == "bf16"
        return {**profile, "fi_tile_tokens": tokens}
    if group in CONFIG["long_context"]["groups"]:
        rows = int(os.environ.get("B1_EP_TILE", "65536"))
        assert rows in (65536, CONFIG["long_context"]["ep_tile_rows"])
        if rows == 32768:
            return {**profile, "port": profile["port"] + "-32k", "ep_tile": rows}
    return profile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def prompt(job):
    entry = CONFIG["prompts"][job["input"]]
    assert sha(entry["prompt"].encode()) == entry["sha256"] == job["prompt_sha256"]
    return entry["prompt"]


def versions():
    packages = {
        d.metadata["Name"].lower(): d.version
        for d in metadata.distributions()
        if d.metadata["Name"]
    }
    return {
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "packages": dict(sorted(packages.items())),
    }


def event(state, job, **kw):
    row = dict(state=state, id=job, utc=stamp(), tick=clock(), **kw)
    print("B1", json.dumps(row), flush=True)
    with (OUT / "logs" / (RUN + ".events")).open("a") as f:
        f.write(json.dumps(row) + "\n")


def sglang_stages(log):
    """Use the serving engine's own per-stage wall timer across all SGLang runs."""
    pairs = re.findall(r"\[(Magi2Base\w+Stage)\] finished in ([0-9.]+) seconds", log)
    phases = ("Reference", "TextEncoding", "Preparation", "Denoising", "Decoding")
    assert [p[0] for p in pairs] == [f"Magi2Base{x}Stage" for x in phases], pairs
    return {k: float(v) for k, v in pairs}, {
        "stage_clock": "SGLang native finished-in seconds",
        "native_seconds": dict(pairs),
    }


def probe(path, job):
    fields = (
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,"
        "nb_read_frames,duration,start_time,sample_rate,channels"
    )
    streams = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                fields,
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    (v,) = [s for s in streams if s["codec_type"] == "video"]
    (a,) = [s for s in streams if s["codec_type"] == "audio"]
    assert int(v["nb_frames"]) == int(v["nb_read_frames"]) > 0
    assert (
        int(a["nb_read_frames"])
        and int(a["sample_rate"]) == 44100
        and a["channels"] == 2
    )
    assert v["codec_name"] == "h264" and a["codec_name"] == "aac"
    assert (v["width"], v["height"]) == (
        (1280, 720) if job["size"] == 720 else (896, 512)
    )
    assert Fraction(v["avg_frame_rate"]) == job["fps"]
    assert all(abs(float(s["duration"]) - job["seconds"]) < 0.25 for s in (v, a)), (
        streams
    )
    assert abs(float(v["duration"]) - float(a["duration"])) < 0.15
    data = path.read_bytes()
    found = re.search(
        rb"x264 - core [\x20-\x7e]+?options: ([\x20-\x7e]+)", data[:1048576]
    )
    assert found, "x264 SEI not found"
    opts = dict(re.findall(r"(\w+)=([^ ]+)", found[1].decode()))
    assert opts["rc"] == "crf" and float(opts["crf"]) == 18, opts
    return {
        "video": v,
        "audio": a,
        "bytes": len(data),
        "sha256": sha(data),
        "crf": float(opts["crf"]),
        "bframes": int(opts["bframes"]),
    }


def mux(video, audio, job, path):
    """Identical local FFmpeg pipeline for Omni and RBA. A1 CRF 18, PCM16 -> AAC."""
    import numpy as np
    import soundfile as sf

    assert video.ndim == 4 and video.dtype == np.uint8 and video.shape[3] == 3
    assert audio.ndim == 2 and audio.shape[1] == 2 and np.isfinite(audio).all()
    wav = path.with_suffix(".wav")
    sf.write(wav, audio, 44100, subtype="PCM_16")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{video.shape[2]}x{video.shape[1]}",
                "-r",
                str(job["fps"]),
                "-i",
                "pipe:",
                "-i",
                str(wav),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "fast",
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(path),
            ],
            input=np.ascontiguousarray(video).tobytes(),
            check=True,
        )
    finally:
        wav.unlink(missing_ok=True)


def record(job, start, end, path, stages, evidence, **kw):
    dest = OUT / "native" / (job["id"] + ".mp4")
    tmp = dest.with_suffix(".part.mp4")
    shutil.copyfile(path, tmp)
    media = probe(tmp, job)
    tmp.replace(dest)
    t = end - start
    fps = int(media["video"]["nb_read_frames"]) / t
    save(
        RAW / (job["id"] + ".json"),
        dict(
            **job,
            run=RUN,
            utc=stamp(),
            tick=[start, end],
            e2e_s=t,
            fps_generated=fps,
            stages=stages,
            streams=media,
            evidence=evidence,
            **kw,
        ),
    )
    event(
        "saved", job["id"], seconds=round(t, 3), frames=media["video"]["nb_read_frames"]
    )


class Timings:
    """Rank-zero CUDA stream spans; full request clock is independent wall time."""

    def __init__(self):
        self.pairs = []

    @contextlib.contextmanager
    def measure(self, key):
        import torch

        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        try:
            yield
        finally:
            b.record()
            self.pairs.append((key, a, b))

    def bind(self, owner, name, key):
        original = getattr(owner, name)

        def timed(*a, **kw):
            with self.measure(key):
                return original(*a, **kw)

        setattr(owner, name, timed)

    def report(self):
        result = {}
        for key, a, b in self.pairs:
            result[key] = result.get(key, 0) + a.elapsed_time(b) / 1000
        self.pairs.clear()
        return result
