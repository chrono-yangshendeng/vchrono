"""Independent integrity checks. --corpus requires the uncompressed local originals."""

import argparse
import base64
import csv
import gzip
import io
import itertools
import json
import math
from collections import Counter
from fractions import Fraction
from statistics import mean

import av

from corpus import HERE, LABEL, clip_path, entry, key, load, native_records, verified
from matrix import matrix
from measure import CONFIG, RAW, sha
from sessions import render as render_sessions


def trace(meta, n, root=RAW):
    path = root / meta["trace"]
    assert sha(path.read_bytes()) == meta["sha256"], path.name
    with gzip.open(path, "rt") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert len(header) == 3 + n * 3
        data = [list(map(float, r)) for r in reader]
    assert len(data) == meta["samples"] and all(len(r) == len(header) for r in data)
    gaps = [1000 * (y[0] - x[0]) for x, y in itertools.pairwise(data)]
    if gaps:
        assert min(gaps) > 0
        assert abs(max(gaps) - meta["max_gap_ms"]) < 0.002
        assert abs(mean(gaps) - meta["mean_gap_ms"]) < 0.001
        assert sum(g > 150 for g in gaps) == meta["gaps_gt150"]
    assert [max(row[3 + 3 * i] for row in data) / 1024 for i in range(n)] == meta[
        "by_gpu_gib"
    ]
    assert max(meta["by_gpu_gib"]) == meta["peak_gib"]
    assert math.isclose(max(row[1] for row in data) / 1024, meta["rss_sum_peak_gib"])
    assert math.isclose(
        mean(mean(r[4::3]) for r in data) / 1000, meta["mean_w"], rel_tol=1e-8
    )
    return data[-1][0]


def video(src, size, frames, audios=1):
    with av.open(src) as f:
        (v,) = f.streams.video
        assert (v.codec_context.width, v.codec_context.height) == size
        assert v.frames == frames and v.codec_context.name == "h264"
        assert v.start_time == 0 and v.average_rate == (12.5 if size[0] == 896 else 25)
        assert len(f.streams.audio) == audios
        for audio in f.streams.audio:
            assert (
                audio.codec_context.name == "aac" and audio.codec_context.channels == 2
            )
            assert audio.codec_context.sample_rate == 44100
            assert (
                abs(float(audio.duration * audio.time_base - v.duration * v.time_base))
                < 0.16
            )
        return [a.metadata.get("handler_name") for a in f.streams.audio]


def audio_packets(path):
    with av.open(str(path)) as f:
        tracks = {s.index: [] for s in f.streams.audio}
        for packet in f.demux(*f.streams.audio):
            if packet.size:
                tracks[packet.stream.index].append(
                    (packet.pts * packet.time_base, sha(bytes(packet)))
                )
        return list(tracks.values())


def check_record(r, corpus, root=HERE):
    k, g = r["id"], r["group"]
    profile = CONFIG["profiles"][g]
    n, sec = profile["n"], r["seconds"]
    frames = {2: 50, 4: 102, 5: 126, 10: 250, 15: 378}[sec] if r["size"] == 720 else 125
    media = r["streams"]
    assert int(media["video"]["nb_read_frames"]) == frames and media["crf"] == 18, k
    assert Fraction(media["video"]["avg_frame_rate"]) == r["fps"]
    assert (
        int(media["audio"]["sample_rate"]) == 44100 and media["audio"]["channels"] == 2
    )
    assert math.isclose(frames / r["e2e_s"], r["fps_generated"])
    assert (
        r["seed"] == 42
        and sha(CONFIG["prompts"][r["input"]]["prompt"].encode()) == r["prompt_sha256"]
    )
    assert trace(r["nvml"], n, root / "raw") <= r["e2e_s"] + 0.000001
    if corpus:
        path = root / "native" / f"{k}.mp4"
        assert sha(path.read_bytes()) == media["sha256"]
        video(str(path), (1280, 720) if r["size"] == 720 else (896, 512), frames)
    if profile["engine"] == "sglang":
        ev = r["evidence"]
        assert r["stages"] == {s: float(x) for s, x in ev["native_seconds"].items()}
        assert (
            len(r["stages"]) == 5
            and 0 < sum(r["stages"].values()) <= r["e2e_s"] + 0.001
        )
        if "discarded" in ev:
            assert "stage_ranks" not in ev and len(ev["pre_export_sha256"]) == 64
        else:
            for stage in r["stages"]:
                assert set(ev["stage_ranks"][stage]) == set(map(str, range(n))), (
                    k,
                    stage,
                )
            scm = CONFIG["sglang_scm_skip"].get(profile["scm"], [])
            expected = [
                0
                if not profile["sol"] or i < profile.get("dense_steps", 3)
                else 4
                if i in scm
                else 40
                for i in range(16)
            ]
            assert len(ev["sol_by_step"]) == n
            for calls in ev["sol_by_step"].values():
                assert calls == expected, (k, calls)
            if "decode_reserved_bytes" in ev:
                assert len(ev["decode_reserved_bytes"]) == n
        return
    assert math.isclose(r["stages"]["pipeline_s"] + r["stages"]["mux_s"], r["e2e_s"])
    ranks = r["evidence"]["ranks"]
    assert len(ranks) == n
    for rank in ranks:
        calls = rank["calls"]
        if profile["engine"] == "omni":
            assert (
                calls["flashinfer"] == 36 * 16
                and rank["banks"] == 36
                and rank["precision"] == profile["precision"]
            )
            if "parallel_world" in rank:
                assert rank["parallel_world"] == rank["sequence_degree"] == n == 8
            if "fi_tile_tokens" in rank:
                assert rank["warm_check"]["different_bf16"] == 0
                assert (
                    profile["precision"] == "bf16" and rank["fi_tile_tokens"] == 114688
                )
                assert bool(calls.get("fi_tiles")) == (sec == 15)
            if profile["sol"]:
                assert calls["sol"] > 0
            continue
        assert (
            calls["steps"] == 16
            and sum(s.startswith("step_") for s in rank["stages"]) == 16
        )
        if g == "R4B":
            assert n == 4 and rank["port"] == "hopper"
            assert calls["hopper_chunked_sdpa"] == 40 * 16
            assert calls["hopper_grouped_moe_fp8"] > 0 and not calls.get("v5_calls")
        if "cache" in rank:
            assert (
                rank["cache"]["reuse_steps"]
                == CONFIG["skip"]
                == rank["cache"]["cache_dit_hits"]
            )
            if profile["options"]["b300_step_cache"] == "agy_hybrid":
                assert (
                    rank["cache"]["peak_cache_bytes"]
                    == 40 * math.ceil(rank["V"] / n) * 4096
                )
            elif profile["options"]["b300_step_cache"] == "s8_legacy":
                assert rank["cache"]["peak_cache_bytes"] == 36 * rank["padded"] * 4096
        if g in ("P", "P15"):
            assert rank["resolved"] == "protect"
            assert rank["sparse"]["visits"] == rank["sparse"]["sparse_calls"] == 104
            assert rank["sparse"]["local_fallbacks"] == 0
        if g in ("V", "P", "H", "P15"):
            assert calls["v5_calls"] > 0 and rank["v5_calibration"]
        if g in ("D", "StockV", "StockD", "Stock"):
            assert not calls.get("v5_calls")
        if g in ("HX", "LX"):
            assert calls["expert_stages"] == 18 * 16
            assert rank["staging"] == {"banks": 18, "source": "pageable", "slots": 1}


def check_dual(corpus):
    root = HERE / "dual"
    summary = load(root / "summary.json")
    assert {r["sec"] for r in summary} == {5, 10}
    for row in summary:
        pair = []
        for slot, rid in enumerate(row["runs"]):
            base = root / str(slot)
            run = load(base / f"runs/{rid}.json")
            assert run["idle"] and run["cards"] == list(range(slot * 4, slot * 4 + 4))
            r = load(base / "raw" / f"{row['request']}.json")
            prime = load(base / "raw" / f"{r['repeat_of']}.json")
            assert rid == prime["run"] == r["run"]
            assert prime["tick"][1] <= r["tick"][0]
            for obs in (prime, r):
                check_record(obs, corpus, base)
            pair.append(r)
        a, b = pair
        assert a["prompt_sha256"] == b["prompt_sha256"]
        assert abs(a["tick"][0] - b["tick"][0]) * 1000 == row["start_skew_ms"] < 500
        wall = max(r["tick"][1] for r in pair) - min(r["tick"][0] for r in pair)
        assert row["wall_s"] == wall and row["gpu_seconds_per_video"] == 4 * wall
        assert (
            row["fps"]
            == sum(int(r["streams"]["video"]["nb_read_frames"]) for r in pair) / wall
        )


def check_panel(panels, corpus):
    from PIL import Image

    observations = load(HERE / "review_key.json")
    assert set(load(HERE / "findings.json")["observations"]) == {
        f"{s}_{t}" for s, t in CONFIG["panel"]
    }
    assert [(p["scene"], p["seconds"]) for p in panels] == list(
        map(tuple, CONFIG["panel"])
    )
    assert observations["observations_sha256"] == sha(
        (HERE / "masked.json").read_bytes()
    )
    assert set(observations["sheets"]) == set(load(HERE / "masked.json")["notes"])
    for name, meta in observations["sheets"].items():
        assert sha((HERE / f"review/{name}.png").read_bytes()) == meta["image_sha256"]
        assert load(HERE / f"review/{name}.json") == meta["rows"]
    for p in panels:
        assert p["sheet_rows"] == p["rows"][:6] == ["D", "H", "P", "S4B", "O", "ON"]
        assert {"S", "SF", "SU"}.issubset(p["rows"]) and len(p["quads"]) == 3
        assert ("R4B" in p["rows"]) == (p["scene"] == "P02")
        for g in p["rows"]:
            k = key(g, p["scene"], p["seconds"])
            if corpus:
                verified(k)
            scores = load(HERE / "scores" / f"{k}.json")
            assert scores["sha256"] == entry(k)["streams"]["sha256"]
            if g != "D":
                assert key("D", p["scene"], p["seconds"]) in scores["refs"]
            if g in ("ON", "S4B"):
                assert (
                    key("O" if g == "ON" else "S", p["scene"], p["seconds"])
                    in scores["refs"]
                )
    for name, data in load(HERE / "details.json")["crops"].items():
        assert data["sha256"] == sha((HERE / "sheets" / f"{name}.png").read_bytes())
    extra = load(HERE / "extensions.json")
    assert extra["sheet_sha256"] == sha((HERE / "sheets/long.png").read_bytes())
    assert extra["four_card"]["sha256"] == sha((HERE / "sheets/four.png").read_bytes())
    for sec, groups, _ in extra["four_card"]["bands"]:
        assert {"D", "R4B", "R4B_repeat"}.issubset(groups)
        first = key("R4B", "P02", sec)
        assert f"{first}_repeat:{first}" in extra["pairs"]
        if "S4B" in groups:
            assert f"{first}:{key('S4B', 'P02', sec)}" in extra["pairs"]
    for keys, pair in extra["pairs"].items():
        assert [entry(k)["streams"]["sha256"] for k in keys.split(":")] == pair[
            "sha256"
        ]
        assert pair["frames"] == len(pair["lpips_by_frame"])
    for folder in ("charts", "sheets", "review", "pilot/sheets", "pilot/review"):
        for path in (HERE / folder).glob("*.png"):
            assert path.stat().st_size < 20 * 2**20
            with Image.open(path) as img:
                assert img.width >= 2200
                img.verify()


def check_rba():
    for i in range(8):
        r = load(HERE / f"tiles/rank_{i}.json")
        assert (
            r["rank"] == i and r["different_bf16"] == r["direct"]["different_bf16"] == 0
        )
        assert r["tiled_bytes"] < r["whole_bytes"]
        assert r["direct"]["extra_32k_bytes"] < r["direct"]["extra_64k_bytes"]
    for t, size in ((2, 720), (5, 720), (10, 720), (15, 720), (10, 540)):
        for g in ("D", "V", "H", "P15" if t == 15 else "P"):
            k = f"{g}_P02_{t}s_{size}_repeat"
            again = entry(k)
            first = entry(again["repeat_of"])
            assert again["run"] == first["run"]
            assert first["tick"][1] < again["tick"][0]
            assert again["prompt_sha256"] == first["prompt_sha256"]
    exact = [
        r
        for r in load(HERE / "summary.json")["exactness"]
        if r["left"].startswith("D_")
    ]
    assert len(exact) == 14 and sum(r["step_hash_count"] for r in exact) == 96
    assert all(
        r["rgb_equal"]
        and r["pcm_equal"]
        and r["mp4_equal"]
        and not r["different_steps"]
        for r in exact
    )
    guard = load(HERE / "runs" / (entry("R4B_P02_5s_720")["run"] + ".json"))
    assert any(e["state"] == "4rank_stack9_rejected" for e in guard["events"])


def check_repeats(rows):
    by_id = {r["id"]: r for r in rows}
    assert {"R4B_P02_2s_720", "R4B_P02_10s_540"}.issubset(by_id)
    for g in ("O", "OX", "ON", "OS", "ONS", "S", "SO", "SF", "SU", "R4B", "S4B"):
        for sec in (5, 10, 15):
            k = key(g, "P02", sec)
            if k not in by_id:
                # A memory/compatibility boundary is not a measured point.
                assert sec == 15 and g in ("R4B", "S4B")
                assert any(
                    run.get("exit") and k in run["jobs"] and k + "_repeat" not in by_id
                    for f in (HERE / "runs").glob(g + "_*.json")
                    if not f.name.endswith(".env.json") and (run := load(f))
                )
                continue
            assert by_id[k + "_repeat"]["repeat_of"] == k
    pairs = load(HERE / "paired.json")["repeats"]
    assert {p["repeat"] for p in pairs} == {
        k for k, r in by_id.items() if r.get("repeat_of")
    }
    for p in pairs:
        a, b = by_id[p["first"]], by_id[p["repeat"]]
        assert a["run"] == b["run"] and a["tick"][1] <= b["tick"][0]
        assert p["mp4_equal"] == (a["streams"]["sha256"] == b["streams"]["sha256"])


def main(corpus, final):
    assert CONFIG == json.loads(json.dumps(matrix()))
    data = load(HERE / "data.json")
    rows = list(native_records())
    assert {r["id"] for r in rows} == {
        r["id"] for r in data["rows"] if r["source"] == "B1"
    }
    for r in rows:
        check_record(r, corpus)
    for f in (HERE / "runs").glob("*.json"):
        if f.name.endswith(".env.json"):
            continue
        report = load(f)
        assert report["idle"], report["run"]
        for name in ("init", "failed"):
            if report.get(name):
                trace(report[name], len(report["cards"]))
        for k in report["completed"]:
            assert entry(k)["run"] == report["run"]
    for f in (HERE / "scores").glob("*.json"):
        score = load(f)
        for k, r in score["refs"].items():
            assert (
                r["reference"] == clip_path(k).stem
                and len(r["lpips_by_frame"]) == r["common_frames"]
            )
            assert abs(mean(r["lpips_by_frame"]) - r["lpips"]) < 2e-6
            assert r["sha256"] == entry(k)["streams"]["sha256"]
            assert -1 <= r["pcm_cos"] <= 1 and 0 <= r["stft_cos"] <= 1
    print("Verified", len(rows), "timed", Counter(r["group"] for r in rows))
    if not final:
        return
    assert all((HERE / "runs" / f"{r['run']}.json").is_file() for r in rows)
    assert (HERE / "sessions.md").read_text() == render_sessions()
    assert data["summary"] == load(HERE / "summary.json")
    assert data["summary"]["samples"] == sum(r["nvml"]["samples"] for r in rows)
    assert data["summary"]["gaps_gt150"] == sum(r["nvml"]["gaps_gt150"] for r in rows)
    check_rba()
    check_repeats(rows)
    check_dual(corpus)
    panels = load(HERE / "media.json")
    assert len(panels) == len(CONFIG["panel"]) + 1
    check_panel(panels[:-1], corpus)
    long = panels[-1]
    assert (long["scene"], long["seconds"]) == ("P02", 15)
    assert long["sheet_rows"] == ["D", "H", "P15", "S", "SF", "SU"]
    assert long["quads"][0]["order"] == ["D", "H", "P15", "SF"]
    assert long["quads"][1]["order"][:3] == ["D", "R4B", "R4B_repeat"]
    assert not any(q["sec"] == 15 for q in data["quality"])
    html = (HERE / "index.html").read_text()
    dataset = json.loads(
        html.split('<script type="application/json" id="dataset">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    assert dataset["raw"] == {r["id"]: r for r in rows}
    assert dataset["rows"] == data["rows"] and dataset["quality"] == data["quality"]
    assert dataset["paired"] == load(HERE / "paired.json")
    assert dataset["copy"] == load(HERE / "findings.json")
    assert dataset["extensions"] == load(HERE / "extensions.json")
    assert dataset["media"] == panels
    for group in ("H", "P", "S4B", "ON", "O", "S", "SF", "SU"):
        assert dataset["paired"]["groups"][f"{group}:D"]["all"]["n"] == len(
            CONFIG["panel"]
        )
    assets = json.loads(
        html.split('<script type="application/json" id="assets">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    previews = load(HERE / "previews.json")
    for chart in (HERE / "charts").glob("*.png"):
        mime, png = assets[chart.stem].split(",", 1)
        assert mime == "data:image/png;base64"
        assert base64.b64decode(png, validate=True) == chart.read_bytes()
    assert previews.keys() == assets["video"].keys()
    assert len(previews) == sum(len(p["rows"]) for p in panels)
    verified_tracks = 0
    for p in panels:
        sheet = HERE / "sheets" / f"{p['scene']}_{p['seconds']}s.png"
        assert sha(sheet.read_bytes()) == p["sheet_sha256"]
        for g in p["rows"]:
            k = key(g, p["scene"], p["seconds"])
            assert k in dataset["raw"]
            raw = base64.b64decode(assets["video"][k], validate=True)
            assert sha(raw) == previews[k]["sha256"]
            video(io.BytesIO(raw), (512, 288), 25 * p["seconds"])
        for quad in p["quads"]:
            path = HERE / "grids" / quad["name"]
            if not corpus and not path.exists():
                continue
            assert sha(path.read_bytes()) == quad["sha256"]
            assert video(str(path), (1920, 1080), 25 * p["seconds"], 4) == [
                LABEL[g] for g in quad["order"]
            ]
            if corpus:
                # Grids stop at the requested duration. AAC is copied; compare
                # both presentation times and the retained prefix of each stream.
                for group, audio in zip(
                    quad["order"], audio_packets(path), strict=True
                ):
                    source = clip_path(key(group, p["scene"], p["seconds"]))
                    (original,) = audio_packets(source)
                    assert audio and audio == original[: len(audio)], (path, group)
                    verified_tracks += 1
    if corpus:
        assert verified_tracks == 4 * (3 * len(CONFIG["panel"]) + 2)
    print(
        len(previews),
        "portable videos;",
        len(panels),
        "panels;",
        verified_tracks,
        "AAC tracks matched to sources",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    main(args.corpus, args.final)
