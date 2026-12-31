"""Validate the public evidence set (and, optionally, the non-Git full corpus)."""

import argparse
import base64
import io
import json
import math
import re
from collections import Counter
from fractions import Fraction

import av
from PIL import Image

from data import build, load
from experiment import EDGE, MAIN, ROOT, digest, job, plan
from portable import HEIGHT, KEYS, MANIFEST, WIDTH, extract
from rate import compare
from run import require_crf18


def media(path, width, height, rate, hz, samples, tracks, decode=False, content=None):
    assert content is not None or path.is_file(), path
    with av.open(io.BytesIO(content) if content is not None else str(path)) as container:
        (video,) = container.streams.video
        assert (video.codec_context.width, video.codec_context.height) == (width, height), path
        assert video.codec_context.name == "h264" and float(video.average_rate) == rate, path
        assert int(video.frames) == samples, path
        assert len(container.streams.audio) == tracks
        for track in container.streams.audio:
            audio = track.codec_context
            assert audio.name == "aac" and audio.sample_rate == hz and audio.channels == 2, path
            assert (
                track.frames > 0 and abs(float(track.duration * track.time_base) - samples / rate) < 0.31
            ), path
        if decode:
            assert sum(1 for _ in container.decode(video=0)) == samples, path
    assert (len(content) if content is not None else path.stat().st_size) < 50_000_000, path


def check_offline(data, embedded, measured):
    assert all(embedded[k] == v for k, v in data.items())
    files = embedded["files"]
    for key in ("diagnostic", "recheck", "edge_10s", "edge_15s"):
        with Image.open(io.BytesIO(base64.b64decode(files[key + ".webp"]))) as preview:
            with Image.open(ROOT / "sheets" / (key + ".png")) as source:
                assert preview.size == source.size and preview.format == "WEBP"
            preview.load()
    for path in (
        "measurements.csv",
        "config.json",
        "raw/controls.json",
        "raw/environment.json",
        "raw/engine_evidence.json",
        "summary.json",
        "results.md",
    ):
        assert files[path].encode("utf-8") == (ROOT / path).read_bytes()
    for item in json.loads(files["prompts/manifest.json"]):
        for tag in ("magi", "h3"):
            assert (
                digest(files["prompts/" + item[tag]["file"]].strip().encode()) == item[tag]["prompt_sha256"]
            )
        if item["first_frame"]:
            assert digest(base64.b64decode(files[item["first_frame"]])) == item["image_sha256"]
    for key in measured:
        for folder in ("raw", "scores"):
            path = f"{folder}/{key}.json"
            assert json.loads(files[path]) == load(ROOT / path)
    a = data["analysis"]
    assert set(a["findings"]["scenes"]) == set(a["ratings"]["panels"])
    diag = a["diagnostics"]
    assert set(diag["stills"]) == set(measured)
    assert set(diag["direct"]) == set(EDGE)
    for scene, rows in diag["direct"].items():
        assert len({(r["reference"], r["id"]) for r in rows}) == 7
        for row in rows:
            new, base = measured[row["id"]], measured[row["reference"]]
            assert new["scene"] == base["scene"] == scene and new["seconds"] == base["seconds"] == 10
            assert new["file_sha256"] == row["sha256"]
            assert base["file_sha256"] == row["reference_sha256"]
            assert math.isclose(
                100 * (new["time"] / base["time"] - 1), row["latency_change_pct"], abs_tol=0.00051
            )
    for g in MAIN:
        entry = diag["piano"][g]
        assert measured[f"{g}_P08_5s_720"]["file_sha256"] == entry["sha256"]
        assert len(entry["beats"]) == 4 and all(b["peaks_hz_db"] for b in entry["beats"])


def check(data, corpus, partial):
    jobs = plan()
    if (ROOT / "raw" / "controls.json").exists():
        jobs.extend(load(ROOT / "raw" / "controls.json"))
    measured = {p["id"]: p for p in data["records"] if p["source"] == "new"}
    reports = data["analysis"].get("failures", {})
    if not partial:
        html = (ROOT / "index.html").read_text()
        assert len(html.encode()) < 50_000_000
        media_blobs = extract(html)
        manifest = load(MANIFEST)
        assert set(media_blobs) == set(manifest) == set(KEYS)
        assert set(data["missing"]) == set(reports.get("unavailable", {})), data["missing"]
        assert len(measured) + len(data["missing"]) == len(jobs)
        assert set(data["quality"]) == set(measured)
        assert len(data["analysis"]["ratings"]["panels"]) == 16
        assert data["analysis"]["ratings"]["masked_sha256"] == digest((ROOT / "masked.json").read_bytes())
        delivered = load(ROOT / "raw" / "delivery.json")
        assert set(delivered) == {k for k, v in measured.items() if v["target"] == 720}
        for k, v in delivered.items():
            assert v["native_sha256"] == measured[k]["file_sha256"]
            video, audio = v["video"], v["audio"]
            assert (video["width"], video["height"], video["avg_frame_rate"]) == (1280, 720, "25/1")
            assert int(video["nb_read_frames"]) == measured[k]["seconds"] * 25
            assert int(audio["sample_rate"]) == 44100 and audio["channels"] == 2
            master = ROOT / "masters" / (k + ".mp4")
            if corpus or master.is_file():
                assert digest(master.read_bytes()) == v["master_sha256"]
    cases = Counter()
    for j in jobs:
        key = j["id"]
        if key not in measured:
            continue
        r = load(ROOT / "raw" / (key + ".json"))
        n = r["nvml"]
        assert n["mean_gap_ms"] < 110, (key, n["mean_gap_ms"])
        assert r["e2e_s"] > 0 and n["peak_gib"] <= data["environment"]["machine"]["memory_mib"] / 1024 + 0.01
        v, a = r["streams"]["video"], r["streams"]["audio"]
        sec = j["seconds"]
        assert all(abs(float(s["duration"]) - sec) < 0.31 for s in (a, v))
        if corpus:
            p = ROOT / "native" / (key + ".mp4")
            assert p.stat().st_size == r["streams"]["bytes"]
            assert digest(p.read_bytes()) == r["streams"]["sha256"]
            assert require_crf18(p)["bframes"] == measured[key]["bframes"]
            media(
                p,
                v["width"],
                v["height"],
                float(Fraction(v["avg_frame_rate"])),
                int(a["sample_rate"]),
                int(v["nb_frames"]),
                1,
            )
        s = data["quality"].get(key)
        if s:
            assert (s["video"]["first_ssim"] is not None) == bool(j["image"])
            assert s["audio"]["rms_dbfs"] >= -55, key
            assert len(load(ROOT / "scores" / (key + ".json"))["video"]["trace"]) == int(v["nb_frames"]) - 1
            if j["group"] not in ("M", "H1", "H2", "H4") and not partial:
                ref = job(
                    "M" if j["model"] == "magi" else "H4",
                    j["scene"],
                    sec,
                    720 if j["requested_short_edge"] == 540 else j["requested_short_edge"],
                )
                if ref["id"] in measured:
                    assert s["relative"]["reference"] == ref["id"], key
                    assert s["relative"]["native"] == (j["requested_short_edge"] != 540)
                    assert isinstance(s["review"], list)
                    cases["relative"] += 1
            if not partial and j["scene"] in ("P09", "P10"):
                assert data["analysis"]["speech"]["results"][key]["sha256"] == r["streams"]["sha256"]
        if key in KEYS and not partial:
            blob = media_blobs[key]
            assert digest(blob) == manifest[key]["sha256"] and len(blob) == manifest[key]["bytes"]
            assert manifest[key]["native_sha256"] == measured[key]["file_sha256"]
            media(key, WIDTH, HEIGHT, 25, 44100, 25 * sec, 1, True, content=blob)
            cases["clips"] += 1
        cases.update(j["purposes"])
    if not partial:
        assert cases["clips"] == 80 and cases["scaling"] == 24 and cases["preview"] == 1
        assert cases["supplement"] == 3 and cases["historical-geometry"] == 9
        for name, panel in data["analysis"]["ratings"]["panels"].items():
            ids = load(ROOT / "review" / (name + ".json"))
            for tag, group in ids.items():
                rated = panel["ratings"][group]
                assert rated["tag"] == tag
                scores, text = load(ROOT / "masked.json")[name][tag]
                assert rated["scores"] == list(map(int, str(scores))) and rated["note"] == text
            for k, (left, right) in data["analysis"]["ratings"]["pairs"].items():
                expected = compare(*(panel["ratings"][g]["scores"] for g in (left, right)))
                assert expected == panel["comparisons"][k]
            if corpus or (ROOT / "grids" / (name + ".mp4")).exists() or name.endswith("_10s"):
                length = int(name.split("_")[1][:-1])
                media(ROOT / "grids" / (name + ".mp4"), 1920, 1080, 25, 44100, length * 25, 4, True)
            if corpus:
                assert all(
                    (ROOT / sub / (name + ".png")).is_file() for sub in ("review", "sheets", "details")
                )
        for path in [*(ROOT / "charts").glob("*.png"), *(ROOT / "sheets").glob("*.png")]:
            with Image.open(path) as im:
                assert im.width >= 2000 and im.height >= 1000
                im.verify()
        embedded = json.loads(
            re.search(r'<script type="application/json" id="dataset">(.*?)</script>', html, re.DOTALL)[1]
        )
        check_offline(data, embedded, measured)
    print("validated", len(measured), "measurements;", dict(cases))
    if measured:
        print(
            "NVML samples:",
            sum(r["samples"] for r in measured.values()),
            "mean gap range (ms):",
            *(round(fn(p["mean_gap"] for p in measured.values()), 3) for fn in (min, max)),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    check(build(), args.corpus, args.partial)
