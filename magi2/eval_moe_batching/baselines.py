"""Read archived measurements directly. A single observation is not a P95."""

import csv
import json
import math
import statistics

from check_env import HERE

MAGI = HERE.parent
H3 = MAGI.parent / "minimax-h3/benchmarks"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def quantile(values, p):
    """Inverse empirical CDF, no interpolation."""
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def price(n_gpu, wall, video_seconds):
    physical = n_gpu * wall * 60 / video_seconds
    return {
        "gpu_s_min": physical,
        "usd4": physical * 4 / 3600,
        "usd6": physical * 6 / 3600,
        "video_s_gpu_h": 216000 / physical,
        "cluster_s_h": video_seconds * 3600 / wall,
    }


def point(
    engine,
    label,
    sample,
    n,
    sec,
    wall,
    latencies,
    source,
    shape,
    *,
    lpips=None,
    ref=None,
    b=1,
    dp=1,
    family="MAGI-2",
    boundary="E2E",
    rank="single",
):
    count = len(latencies)
    return {
        "engine": engine,
        "model": family,
        "label": label,
        "n": n,
        "dp": dp,
        "b": b,
        "sec": sec,
        "shape": shape,
        "requests": count,
        "wall_s": wall,
        "latency_s": statistics.mean(latencies),
        "p50": quantile(latencies, 0.5) if count > 1 else None,
        "p95": quantile(latencies, 0.95) if count > 1 else None,
        "sample": sample,
        "source": source,
        "boundary": boundary,
        "rank": rank,
        "lpips": lpips,
        "reference": ref,
        **price(n, wall, sec * count),
    }


def historical():
    previous = MAGI / "eval_complex_h3"
    rba = MAGI / "eval_rba_sparse"
    lx = MAGI / "eval_lightx2v"
    rq = {(x["id"], x["ref_group"]): float(x["lpips"]) for x in rows(rba / "quality.csv") if x["lpips"]}
    lq = {x["id"]: (float(x["lpips"]), x["reference"]) for x in rows(lx / "quality.csv") if x["lpips"]}
    # Only repeated shape-matched P02 measurements. Never stitch a latency
    # distribution across different engines, quality recipes or clips.
    for path, selected in (
        (rba, {"D", "H", "P", "O", "ON", "OX", "OS", "ONS", "S", "SF", "SU"}),
        (lx, {"B", "T", "S80", "S90", "S95"}),
    ):
        index = {x["id"]: x for x in rows(path / "measurements.csv")}
        for key, x in index.items():
            g = x["group"]
            if (
                g not in selected
                or x["n"] != "8"
                or x["scene"] != "P02"
                or x["target"] != "720"
                or x["sec"] not in ("5", "10")
                or not key.endswith("_repeat")
            ):
                continue
            sec = int(x["sec"])
            orig = key.removesuffix("_repeat")
            assert orig in index and x["gpu"] == "B200-R"
            comparable = x["sha256"] == index[orig]["sha256"]
            if path == lx:
                name = "LightX2V"
                score, ref = lq.get(orig, (None, None))
            else:
                name = "RBA" if g in ("D", "H", "P") else "Omni" if g.startswith("O") else "SGLang"
                score = rq.get((orig, "D"))
                ref = f"D_P02_{sec}s_720" if score is not None else None
            # If repeat bytes differ, show the exact score provenance, not a
            # purported score computed on the timed file.
            if score is not None and not comparable:
                ref += f" · score on {orig} (first)"
            yield point(
                f"{name} · B200",
                x["label"],
                "P02 · hot",
                8,
                sec,
                float(x["time_s"]),
                [float(x["time_s"])],
                f"{path.name}/{x['path']}",
                "1280×720/25",
                lpips=score,
                ref=ref,
                boundary=x["clock"],
                rank="hot",
            )
    for x in json.loads((rba / "dual/summary.json").read_text()):
        yield point(
            "SGLang · B200",
            "Mixed D3 S5 · 2×4",
            "P02 · paired",
            8,
            x["sec"],
            x["wall_s"],
            x["latencies"],
            "eval_rba_sparse/dual/summary.json",
            "1280×720/25",
            dp=2,
            boundary="two concurrent loopback requests",
            rank="paired",
        )
    labels = {
        "H4": "H3 BF16 U4",
        "HS": "H3 SubBlock + Cache-DiT",
        "M": "Omni BF16 R20",
        "MD3": "SGLang Mixed D3 S5",
        "MF": "SGLang FP8 FA4",
        "MN": "SGLang Mixed FA4",
        "MS": "SGLang Mixed FA4 S5",
    }
    for x in rows(previous / "measurements.csv"):
        g = x["group"]
        if (
            x["source"] != "new"
            or g not in labels
            or x["scene"] != "P02"
            or x["seconds"] not in ("5", "10")
            or x["target"] not in ("720", "540")
        ):
            continue
        h3 = g in {"H4", "HS"}
        score, ref = lq.get(x["id"], (None, None))
        if g == "MD3" and x["target"] == "720":
            score = rq.get(("A1" + x["id"], "A1M"))
            ref = x["id"].replace("MD3_", "M_") if score is not None else None
        yield point(
            "H3 · GB200" if h3 else "Track A · GB200",
            labels[g],
            "P02 · A",
            int(x["n"]),
            int(x["seconds"]),
            float(x["time"]),
            [float(x["time"])],
            f"eval_complex_h3/{x['link']}",
            x["shape"].replace(" @ ", "/"),
            lpips=score,
            ref=ref,
            family="MiniMax H3" if h3 else "MAGI-2",
            boundary=x["boundary"],
        )
    md = (H3 / "gb200_e.md").read_text()
    for case in (
        "u4",
        "u4_10s",
        "u4_both_5s",
        "u4_both_10s",
        "dp1_c2",
        "dp1_c4",
        "dp2_c2",
        "dp2_c4",
        "dp4_c4",
    ):
        key = f"gb200_e_sg_{case}"
        rel = f"results/gb200_e/{key}.json"
        assert rel in md
        x = json.loads((H3 / rel).read_text())
        c, m = x["config"], x["metrics"]
        assert x["source"] == "measured" and c["total_gpus"] == 4 and c["precision"] == "bf16"
        label = "SubBlock + Cache-DiT" if c["cache_dit"] else "BF16"
        label += f" DP{c['dp']} C{c['concurrency']}"
        yield point(
            "H3 · GB200",
            label,
            "InferenceX",
            4,
            c["duration_sec"],
            m["wall_s"],
            [r["e2e_s"] for r in x["requests"]],
            "minimax-h3/benchmarks/" + rel,
            f"{c['width']}×{c['height']}/24",
            dp=c["dp"],
            family="MiniMax H3",
            boundary="FIFO, queue included · aggregate wall",
            rank="stream",
        )
    first = json.loads((MAGI / "summary_measured.json").read_text())
    for x in first["ok"]:
        if x["num_gpus"] != 4 or x["sec"] not in (5, 10) or x["engine"] != "sglang":
            continue
        yield point(
            "Initial · GB200",
            x["case_id"],
            "standard",
            4,
            x["sec"],
            x["e2e_s"],
            [x["e2e_s"]],
            f"summary_measured.json#{x['case_id']}",
            "1280×720/25" if x["res"] == "720p" else "896×512/12.5",
        )
    for path in sorted((MAGI / "compare_videos").glob("0[2-8]_*.json")):
        x = json.loads(path.read_text())
        vid = x["meta"]["video"]
        yield point(
            "Initial · GB200",
            x["label"],
            "vivid",
            4,
            10,
            x["e2e_s"],
            [x["e2e_s"]],
            f"compare_videos/{path.name}",
            f"{vid['width']}×{vid['height']}/{vid['avg_frame_rate']}",
        )


if __name__ == "__main__":
    import collections

    records = list(historical())
    print(collections.Counter((x["engine"], x["sec"]) for x in records))
    for row in records:
        if row["rank"] in ("stream", "hot") and (row["sec"] == 10 or row["dp"] > 1):
            print(
                row["label"],
                row["sec"],
                round(row["wall_s"], 2),
                round(row["gpu_s_min"], 2),
                row["lpips"],
            )
