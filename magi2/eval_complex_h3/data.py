"""Build a provenance-preserving table. No fits, predictions or missing-point imputation."""

import csv
import gzip
import itertools
import json
import math
import statistics
from collections import Counter
from fractions import Fraction

from experiment import CASES, PROFILES, ROOT, digest, inputs, plan, profile

UNIT_PRICE = 5
BASE_COMMIT = "fc0a9832ab32160eeae7575a094dc7dbd72d6b0e"
ARCHIVE = f"https://github.com/chrono-yangshendeng/vchrono/blob/{BASE_COMMIT}/"
LABELS = {k: p[0] for k, p in PROFILES.items()}
LABELS.update(
    H8="H3 · BF16 U8",
    HC="H3 · Cache-DiT",
    HB="H3 · SubBlock 0.75",
    MSOL="MAGI-2 · Mixed D3",
    MFSOL="MAGI-2 · FP8 D3",
    MFC="MAGI-2 · FP8 S5",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, content):
    path.write_text(
        json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def point(
    key, group, src, n, seconds, size, shape, frames, time, peak, power, url, note, scene=None, gpu="GB200"
):
    assert frames > 0 and time > 0
    return {
        "id": key,
        "group": group,
        "source": src,
        "scene": scene,
        "gpu": gpu,
        "n": n,
        "seconds": seconds,
        "target": size,
        "shape": shape,
        "frames": frames,
        "time": time,
        "throughput": frames / time,
        "per_gpu": frames / time / n,
        "peak": peak,
        "power": power,
        "gpu_s": n * time,
        "cost": UNIT_PRICE * n * time / (60 * seconds),
        "link": url,
        "boundary": note,
    }


def history():
    root = ROOT.parent
    magi = load(root / "summary_measured.json")["ok"]
    patterns = {
        "M": "om_4g_bf16_u4_r20_720p_{s}s",
        "MF": "sg_4g_fp8_u4_720p_{s}s_dense",
        "MFC": "sg_4g_fp8_u4_720p_{s}s_s5",
        "MD3": "sg_4g_nvfp4_sol_720p_{s}s_s5",
        "MS": "sg_4g_nvfp4_cost_720p_{s}s_s5",
        "MN": "sg_4g_nvfp4_cost_720p_{s}s_dense",
        "MW": "sg_4g_nvfp4_w4a4_720p_{s}s_s5",
        "MSOL": "sg_4g_nvfp4_sol_720p_{s}s_dense",
        "MFSOL": "sg_4g_fp8_sol_720p_{s}s_dense",
    }
    names = {fmt.format(s=s): g for g, fmt in patterns.items() for s in [5, 10, 15]}
    names["sg_4g_nvfp4_cost_540p_10s_s5"] = "MS"
    for e in magi:
        key = e["case_id"]
        if key not in names:
            continue
        r = load(root / "results" / (key + ".json"))
        assert r["status"] == "ok" and r["e2e_s"] == e["e2e_s"]
        v = r["media"]["video"]
        yield point(
            key,
            names[key],
            "historical",
            4,
            e["sec"],
            int(e["res"][:-1]),
            f"{v['width']}×{v['height']} @ {e['fps_cfg']}",
            int(v["nb_frames"]),
            r.get("e2e_with_mp4_s", r["e2e_s"]),
            e["vram_gib"],
            e["power_w"],
            ARCHIVE + "magi2/results/" + key + ".json",
            "标准样例 · 含 MP4；计时段 NVML",
        )
    for pos, group in [("01", "M"), ("06", "MD3")]:
        (source,) = (root / "compare_videos").glob(pos + "_*.json")
        rec = load(source)
        frames = rec["frames"] if pos == "01" else int(rec["meta"]["video"]["nb_frames"])
        yield point(
            rec["id"],
            group,
            "night",
            4,
            10,
            720,
            "1280×720 @ 25",
            frames,
            rec["e2e_s"],
            None,
            None,
            ARCHIVE + "magi2/compare_videos/" + source.name,
            "夜市 · 不含封装" if pos == "01" else "夜市 · HTTP 含封装",
        )
    base = root.parent / "minimax-h3/benchmarks/results/gb200_e"
    cases = {f"u{n}": f"H{n}" for n in (1, 2, 4, 8)}
    cases.update({"u4_10s": "H4", "u4_15s": "H4", "u4_fp8": "HF"})
    for mask, group in [("sparse", "HB"), ("cache", "HC"), ("both", "HS")]:
        cases.update({f"u4_{mask}_{sec}s": group for sec in (5, 10)})
    for suffix, g in cases.items():
        f = base / f"gb200_e_sg_{suffix}.json"
        r = load(f)
        c, m = r["config"], r["metrics"]
        assert c["concurrency"] == c["dp"] == 1 and all(q["steps"] == 49 for q in r["requests"])
        assert math.isclose(m["total_fps"], c["frames"] / m["e2e_latency_s"], rel_tol=0.001)
        yield point(
            r["id"],
            g,
            "historical",
            c["total_gpus"],
            c["duration_sec"],
            c["height"],
            f"{c['width']}×{c['height']} @ {r['protocol']['fps']}",
            c["frames"],
            m["e2e_latency_s"],
            m["timed_vram_gib"],
            m["gpu_power_avg_w"],
            ARCHIVE + "minimax-h3/benchmarks/results/gb200_e/" + f.name,
            f"gb200_e · FIFO 含封装 · {len(r['requests'])} 次均值 · 计时段 NVML",
        )


def external():
    ref = load(ROOT / "external.json")
    for k in ref["points"]:
        key = k["gpu"] + str(k["n"])
        yield point(
            key,
            k["gpu"],
            "external",
            k["n"],
            10,
            720,
            "1280×720 @ 25",
            250,
            k["pipeline_s"],
            k["allocated_gib"],
            None,
            ref["sources"][k["source"]]["url"],
            f"外部 {k['label']} · 不含封装 · PyTorch 峰值",
            gpu=k["gpu"],
        )


def validate_trace(nv, n, duration):
    path = ROOT / "raw" / nv["trace"]
    assert nv["period_ms"] == 100 and digest(path.read_bytes()) == nv["trace_sha256"]
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == nv["samples"] and len(rows) >= 2
    t = [float(row["t_s"]) for row in rows]
    assert 0 <= t[0] < 0.5 and all(a < b for a, b in itertools.pairwise(t))
    assert t[-1] <= duration + 0.001 and t[-1] >= duration - 1
    assert math.isclose(1000 * (t[-1] - t[0]) / (len(t) - 1), nv["mean_gap_ms"], abs_tol=0.002)
    gaps = [1000 * (b - a) for a, b in itertools.pairwise(t)]
    assert math.isclose(max(gaps), nv["max_gap_ms"], abs_tol=0.002)
    for rank in range(n):
        peak = max(int(row[f"g{rank}_MiB"]) for row in rows) / 1024
        watts = statistics.mean(int(row[f"g{rank}_mW"]) for row in rows) / 1000
        assert peak == nv["per_rank_peak_gib"][rank] and math.isclose(watts, nv["per_rank_w"][rank])
    assert max(nv["per_rank_peak_gib"]) == nv["peak_gib"]
    assert statistics.mean(nv["per_rank_w"]) == nv["mean_w"]
    return {
        "gaps_over_150ms": sum(g > 150 for g in gaps),
        "gaps_over_500ms": sum(g > 500 for g in gaps),
    }


def measured(j):
    f = ROOT / "raw" / (j["id"] + ".json")
    r = load(f)
    assert all(r[k] == val for k, val in j.items()) and profile(j["group"]) == r["config"]
    inputs(j)
    v, a, nv = r["streams"]["video"], r["streams"]["audio"], r["nvml"]
    assert v["codec_type"] == "video" and a["codec_type"] == "audio" and a["channels"] == 2
    assert int(a["nb_read_frames"]) > 0 and int(v["nb_read_frames"]) == int(v["nb_frames"])
    n = r["config"]["gpus"]
    gap_counts = validate_trace(nv, n, r["e2e_s"])
    assert (ROOT / "raw" / (r["initialization"] + ".json")).is_file()
    opts = r["streams"].get("x264")
    if not opts:
        # The Omni run preceded the SEI guard. Preserve its original raw JSON
        # and join the independent bitstream audit only by exact file digest.
        assert j["group"] == "M"
        opts = load(ROOT / "pilot/encoding.json")["records"][j["id"]]
        assert opts["sha256"] == r["streams"]["sha256"]
    assert opts["rc"] == "crf" and opts["crf"] == 18
    result = point(
        j["id"],
        j["group"],
        "new",
        n,
        j["seconds"],
        j["requested_short_edge"],
        f"{v['width']}×{v['height']} @ {float(Fraction(v['avg_frame_rate'])):g}",
        int(v["nb_read_frames"]),
        r["e2e_s"],
        nv["peak_gib"],
        nv["mean_w"],
        "raw/" + f.name,
        r["boundary"],
        j["scene"],
    )
    result.update(
        purposes=j["purposes"],
        samples=nv["samples"],
        mean_gap=nv["mean_gap_ms"],
        max_gap=nv["max_gap_ms"],
        file_sha256=r["streams"]["sha256"],
        video_s=float(v["duration"]),
        audio_s=float(a["duration"]),
        hz=int(a["sample_rate"]),
        crf=opts["crf"],
        bframes=opts["bframes"],
        file_bytes=r["streams"]["bytes"],
        **gap_counts,
    )
    assert math.isclose(result["throughput"], r["fps"])
    return result


def build():
    rows = plan()
    env = load(ROOT / "raw/environment.json")
    assert env["prompts_sha256"] == digest((ROOT / "prompts/manifest.json").read_bytes())
    assert env["plan_sha256"] == digest((ROOT / "config.json").read_bytes())
    assert rows == load(ROOT / "config.json")["jobs"]
    supplement = ROOT / "raw" / "controls.json"
    if supplement.exists():
        from geometry import controls

        assert load(supplement) == controls()
        rows.extend(controls())
    assert len({j["id"] for j in rows}) == len(rows)
    measured_rows, quality, missing = [], {}, []
    for j in rows:
        key = j["id"]
        if not (ROOT / "raw" / (key + ".json")).exists():
            missing.append(key)
            continue
        p = measured(j)
        if key == "MD3_P02_10s_540":
            evidence = load(ROOT / "raw/engine_evidence.json")["MD3"]
            assert "valid=58363 < min_seq_len=65536" in evidence["sol_length_gate"]
            p["boundary"] += "; Mixed + S5, Sol short_seq fallback to dense (58363 < 65536)"
        measured_rows.append(p)
        f = ROOT / "scores" / (key + ".json")
        if f.exists():
            s = load(f)
            assert s["sha256"] == p["file_sha256"]
            for name in ("trace", "trace_columns"):
                s["video"].pop(name)
            quality[key] = s
    for key, s in quality.items():
        if s["relative"]:
            ref = s["relative"]["reference"]
            assert ref.split("_")[1:3] == key.split("_")[1:3] and ref[0] == key[0]
            assert quality[ref]["sha256"] == s["reference_sha256"]
    combined = [*measured_rows, *history(), *external()]
    data = {
        "records": combined,
        "quality": quality,
        "environment": env,
        "labels": LABELS,
        "missing": missing,
        "goals": [CASES[f"P{i:02}", 5] for i in range(1, 13)],
        "price": UNIT_PRICE,
        "planned": len(rows),
        "gate": load(ROOT / "gate.json"),
        "analysis": {},
    }
    for name in ("ratings", "speech", "diagnostics", "findings", "failures"):
        f = ROOT / (name + ".json")
        if f.exists():
            data["analysis"][name] = load(f)
    if (ROOT / "landmarks.json").exists():
        marks = load(ROOT / "landmarks.json")["results"]
        assert all(r["sha256"] == quality[k]["sha256"] for k, r in marks.items())
        data["analysis"]["landmarks"] = {key: row["summary"] for key, row in marks.items()}
    if "ratings" in data["analysis"]:
        from summary import summarize

        data["analysis"]["summary"] = summarize(data)
        write(ROOT / "summary.json", data["analysis"]["summary"])
    write(ROOT / "data.json", data)
    with (ROOT / "measurements.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for p in combined for k in p)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(combined)
    print(Counter(p["source"] for p in combined), "scored", len(quality), "missing", len(missing))
    return data


if __name__ == "__main__":
    build()
