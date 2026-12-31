"""Check the public evidence chain; --native also decodes the original media."""

import argparse
import csv
import gzip
import math
import os
import subprocess

import numpy as np

from analyze import RAW, dual, ingest, initial_curve, scaling
from baselines import historical, price
from check_env import HERE, save, sha
from run import load


def media(path, audio_count):
    import json

    streams = json.loads(
        subprocess.check_output(
            [
                os.getenv("FFPROBE", "ffprobe"),
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,codec_name,nb_read_frames,nb_frames,channels,sample_rate,avg_frame_rate,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"]
    (v,) = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    assert len(audio) == audio_count and len(streams) == audio_count + 1
    assert int(v["nb_frames"]) == int(v["nb_read_frames"]) > 0 and v["codec_name"] == "h264"
    for a in audio:
        assert a["channels"] == 2 and a["codec_name"] == "aac" and int(a["sample_rate"]) == 44100
        assert int(a["nb_read_frames"]) > 0 and abs(float(a["duration"]) - float(v["duration"])) < 0.25
    return int(v["nb_read_frames"])


def meter(d, record):
    with gzip.open(d / "nvml.csv.gz", "rt") as f:
        rdr = csv.reader(f)
        assert next(rdr)[-1] == "rss_bytes"
        data = np.array(list(rdr), dtype=float)
    assert data.shape == (record["samples"], 14)
    assert np.isfinite(data).all() and np.all(np.diff(data[:, 0]) > 0)
    assert 0 <= data[0, 0] < data[-1, 0] <= record["wall_s"] + 1e-6
    assert math.isclose(data[:, 1:13:3].max() / 2**30, record["peak_gib"])
    assert math.isclose(data[:, 2:13:3].mean() / 1000, record["mean_w"])
    assert math.isclose(data[:, -1].max() / 2**30, record["rss_gib"])
    t = data[:, 0].copy()
    t[0] = 0
    seconds = np.diff(t, append=record["wall_s"])
    energy = seconds @ data[:, 2:13:3].sum(axis=1) / 1e6
    assert math.isclose(energy / record["video_seconds"], record["kj_s"], rel_tol=2e-6)


def validate(native=False, write=False):
    inputs = load(HERE / "inputs.json")
    measured, frames, clips, samples = [], 0, 0, 0
    for d in sorted(RAW.iterdir()):
        if not (d / "complete.json").exists():
            assert not (d / "end.json").exists() or (d / "failed.json").exists()
            continue
        assert not (d / "failed.json").exists()
        info = load(d / "begin.json")
        j = info["job"]
        assert [r["scene"] for r in info["requests"]] == j["prompts"]
        for r in info["requests"]:
            p = inputs["prompts"][f"{r['scene']}_{j['seconds']}"]
            assert r["sha256"] == p["sha256"]
        row, steps = ingest(d)
        if row is None:
            continue
        measured.append(row)
        meter(d, row)
        for rank in range(4):
            trajectory = load(d / f"rank{rank}.json")
            assert trajectory["layout"]["dit_batch"] == j["b"]
            assert trajectory["layout"]["attn_pairs"] == sum(
                sum(lengths) ** 2 for lengths in trajectory["layout"]["vat"]
            )
            for step in trajectory["steps"]:
                assert step["closure_pct"] < 3
                assert step["local_expert_calls"] == len(step["routed_layer_ms"])
                if step["full"] == 40:
                    assert step["local_expert_calls"] == 36 and step["ep_a2a"] == 72
                    assert step["ulysses_a2a"] == 80
        if j["steps"] != 16:
            continue
        assert len(steps) == 16 and len(set(j["prompts"])) == j["b"]
        clips += j["b"]
        frames += row["frames"]
        samples += row["samples"]
        if native:
            for ident, meta in load(d / "streams.json").items():
                path = d / f"{ident}.mp4"
                assert sha(path) == meta["sha256"]
                assert media(path, 1) == int(meta["video"]["nb_read_frames"])
    assert measured == load(HERE / "measurements.json")
    profiles = load(HERE / "roofline.json")["cases"]
    assert initial_curve(measured, profiles) == load(HERE / "initial.json")
    assert scaling(measured, profiles) == load(HERE / "scaling.json")
    assert list(dual(measured)) == load(HERE / "concurrency.json")
    costs = load(HERE / "cost.json")
    history = list(historical())
    assert costs[: len(history)] == history
    for c in costs:
        for key, value in price(c["n"], c["wall_s"], c["sec"] * c["requests"]).items():
            assert math.isclose(c[key], value)
    proofs = []
    for kind in ("quality", "stable_quality"):
        if not (HERE / f"{kind}.json").exists():
            continue
        data = load(HERE / f"{kind}.json")
        for x in data["scores"]:
            left, right = RAW / x["left"], RAW / x["right"]
            assert x["frames"] == len(x["lpips_by_frame"])
            assert math.isclose(float(np.mean(x["lpips_by_frame"])), x["lpips"])
            hashes = []
            for d, key in [(left, "reference_sha256"), (right, "candidate_sha256")]:
                assert load(d / "streams.json")[x["scene"]]["sha256"] == x[key]
                if native:
                    with np.load(d / f"{x['scene']}.npz") as obj:
                        import hashlib

                        hashes.append(
                            {m: hashlib.sha256(obj[m].tobytes()).hexdigest() for m in ("video", "audio")}
                        )
            if native:
                for m in ("video", "audio"):
                    assert (hashes[0][m] == hashes[1][m]) == x[m]["bit_equal"]
                proofs.append(
                    {"scene": x["scene"], "left": x["left"], "right": x["right"], "sha256": hashes}
                )
        for item in data["media"]:
            name = item["scene"] + ("_stable" if kind.startswith("stable") else "")
            assert sha(HERE / "media" / (name + ".png")) == item["png"]
            if "mp4" in item:
                path = HERE / "media" / (name + ".mp4")
                assert sha(path) == item["mp4"] and media(path, 3) == 125
    if write:
        assert native
        save(
            HERE / "verified.json",
            {
                "batches": sum(x["steps"] == 16 for x in measured),
                "clips": clips,
                "frames": frames,
                "nvml": samples,
                "latent_pairs": proofs,
            },
        )
    else:
        manifest = load(HERE / "verified.json")
        assert (clips, frames, samples) == (manifest["clips"], manifest["frames"], manifest["nvml"])
        if native:
            assert proofs == manifest["latent_pairs"]
    print("verified:", clips, "clips,", frames, "frames,", samples, "NVML samples,", len(costs), "costs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    validate(args.native, args.write)
