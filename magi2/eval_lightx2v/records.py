"""Turn closed-session NVML streams and individual request fences into auditable tables."""

import csv
import gzip
import itertools
import json
import math
import statistics as st
from functools import lru_cache

from experiment import HERE, HISTORY, LABELS, UPSTREAM, digest, save

REF = HERE.parent / "eval_rba_sparse"
A1 = HERE.parent / "eval_complex_h3"
USD = 5.0
HIST = {
    "D": "RBA Dense",
    "V": "RBA Dense + v5",
    "H": "RBA Hybrid",
    "P": "RBA Protect104",
    "P15": "RBA Protect104",
    "SF": "SGLang D3+S5",
    "SU": "SGLang D0+S7",
    "S4B": "SGLang Mixed",
    "O": "Omni FI BF16",
    "ON": "Omni FI NVFP4",
    "R4B": "RBA FP8",
    "D3": "首轮 MAGI Mixed",
    "FP8": "首轮 MAGI FP8",
    "R20": "首轮 Omni BF16 R20",
    "H4": "H3 BF16",
    "HS": "H3 SubBlock + Cache",
    "HF": "H3 MXFP8",
    "M": "MAGI Omni BF16",
    "MD3": "MAGI Mixed D3+S5",
    "MF": "MAGI FP8",
}


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(name, items, columns=None):
    columns = columns or list(dict.fromkeys(k for r in items for k in r))
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        output = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        output.writeheader()
        output.writerows(items)


def cost(sec, latency, n):
    return USD * n * latency / (60 * sec)


@lru_cache(maxsize=2)
def samples(run):
    manifest = load(HERE / "runs" / f"{run}.json")
    assert manifest["commit"] == UPSTREAM
    n = manifest["n"]
    assert manifest["idle_before"] == [[i, 0, 0] for i in range(8)]
    if "idle_after" in manifest:
        path = HERE / "traces" / f"{run}.csv.gz"
        assert digest(path) == manifest["trace_sha"]
        assert manifest["idle_before"] == manifest["idle_after"]
        with gzip.open(path, "rt") as fp:
            raw = list(csv.reader(fp))
    else:
        from recover import RUN, prefix

        manifest = load(HERE / "interruption.json")
        assert manifest["run"] == run == RUN and manifest["post_run_smi"] is None
        raw = prefix()
    columns = raw[0]
    assert columns[0] == "mono_ns" and len(columns) == 4 + 3 * n
    rows = [[int(r[0]), *map(int, r[2:])] for r in raw[1:]]
    assert len(rows) == manifest["samples"]
    assert all(a[0] < b[0] for a, b in itertools.pairwise(rows))
    return rows


def telemetry(run, n, start, end):
    sequence = samples(run)
    assert sequence[0][0] < start < end < sequence[-1][0]
    data = [r for r in sequence if start <= r[0] < end]
    assert len(data) >= 2
    gaps = [(b[0] - a[0]) / 1e6 for a, b in itertools.pairwise(data)]
    peaks = [max(r[1 + 3 * i] for r in data) / 1024 for i in range(n)]
    return {
        "samples": len(data),
        "peak_gib": max(peaks),
        "rss_gib": max(r[-2] for r in data) / 2**30,
        "mean_w": st.mean(r[2 + 3 * i] for r in data for i in range(n)) / 1000,
        "mean_util": st.mean(r[3 + 3 * i] for r in data for i in range(n)),
        "mean_gap_ms": st.mean(gaps),
        "max_gap_ms": max(gaps),
        "gaps_gt150": sum(x > 150 for x in gaps),
        "mean_card_peak_gib": st.mean(peaks),
    }


def parse(path):
    data = load(path)
    group, n, run = data["group"], data["n"], data["run"]
    conf = load(HERE / "config" / f"{run}.json")
    ranks = data["ranks"]
    assert [r["rank"] for r in ranks] == list(range(n))
    r = ranks[0]
    a, b = r["start_ns"], r["end_ns"]
    duration = (b - a) / 1e9
    parts = {
        k: r[k] for k in ("encode_s", "denoise_s", "bridge_s", "decode_s", "mux_s")
    }
    assert abs(sum(parts.values()) - duration) < 1e-6
    steps = data["steps"] + 4 * int(data["progressive"])
    calls = (
        "fa4"
        if group in ("B", "F")
        else "sparse"
        if group.startswith("S") or group == "Z"
        else "dense"
    )
    precision = (
        "experts_torch.bfloat16" if group == "B" else "experts_torch.float8_e4m3fn"
    )
    for rank in ranks:
        assert len(rank["steps_s"]) == steps and rank["calls"][calls] == 40 * steps
        assert rank["calls"].get("wave", 0) == (40 * steps if group == "W" else 0)
        assert rank["calls"][precision] >= steps * 36
        if calls == "sparse":
            assert rank["masks"] and sum(
                m["calls"] for m in rank["masks"]
            ) == steps * 40 * (8 // n)
            for item in rank["masks"]:
                assert (
                    item["min_hits"] == len(item["pinned"]) and not item["bad_entries"]
                )
                assert item["nk"] - 1 in item["pinned"]
                lengths = rank["lengths"][str(item["n"])]
                assert sum(lengths) == item["n"]
                if data["role"] != "warmup" and len(lengths) == 3:
                    # A passing compact-list check alone doesn't prove that a
                    # budget-limited mask covered the full audio and text spans.
                    condition = range(lengths[0] // 128, math.ceil(sum(lengths) / 128))
                    assert set(condition).issubset(item["pinned"])
    video = data["streams"]["video"]
    frames = int(video["nb_read_frames"])
    sec, key = data["sec"], data["id"]
    if data["role"] == "repeat":
        base = load(HERE / "raw" / (data["reference"] + ".json"))
        assert base["run"] == run and base["ranks"][0]["end_ns"] <= a
        for k in ("scene", "fps", "sec", "seed", "target", "prompt_sha256", "group"):
            assert base[k] == data[k]
    label = LABELS[group]
    selectors = r["masks"]
    keyframes = r["lengths"]
    point = dict(
        id=key,
        source="B2",
        group=group,
        label=label,
        gpu="B200-R",
        n=n,
        scene=data["scene"],
        sec=sec,
        target=data["target"],
        width=int(video["width"]),
        height=int(video["height"]),
        rate=data["fps"],
        frames=frames,
        role=data["role"],
        time_s=duration,
        per_gpu=frames / duration / n,
        fps=frames / duration,
        cost=cost(sec, duration, n),
        **telemetry(run, n, a, b),
        **parts,
        step_s=parts["denoise_s"] / steps,
        step_median_s=st.median(r["steps_s"]),
        steps=steps,
        calls=r["calls"][calls],
        ep_calls=r["calls"][precision],
        kernel=calls,
        load_s=conf["load_s"],
        resident=len(conf["resident"]),
        max_tokens=max(map(int, keyframes)),
        sparsity=conf["config"].get("sage2_sparsity"),
        actual_sparsity=(
            1 - selectors[0]["keep"] / selectors[0]["nk"] if selectors else None
        ),
        protected=len(selectors[0]["pinned"]) if selectors else None,
        checked_lists=sum(m["checked_lists"] for i in ranks for m in i["masks"]),
        calibrations=len(r["waves"]),
        donated_rows=sum(i["calls"].get("donated", 0) for i in ranks),
        skew_ms=(max(i["start_ns"] for i in ranks) - min(i["start_ns"] for i in ranks))
        / 1e6,
        sha256=data["streams"]["sha256"],
        prompt_sha256=data["prompt_sha256"],
        seed=data["seed"],
        crf=data["streams"]["crf"],
        run=run,
        trace_prefix=run == load(HERE / "interruption.json")["run"],
        repeat_of=data["reference"],
        clock="同步请求至本机 MP4 写完，排除复制和验证",
        path=f"raw/{path.name}",
    )
    return point


def history():
    first = {r["case_id"]: r for r in load(HERE.parent / "summary_measured.json")["ok"]}
    for r in read(REF / "measurements.csv"):
        source, group = r["source"], r["group"]
        if group not in HIST or int(r["sec"]) not in (5, 10, 15) or r["prime"]:
            continue
        if source == "B1" and r["scene"] == "P02":
            role = "repeat" if r["repeat"] else "first"
            if group == "V":
                assert int(r["v5_calls"]) > 0 and r["port"] == "sm100"
        elif source == "first" and r["scene"] == "standard":
            role = "single"
            summary = first[r["id"]]
            raw = load(HERE.parent / "results" / (r["id"] + ".json"))
            assert raw["e2e_s"] == summary["e2e_s"]
            assert summary["num_gpus"] == 4 and summary["sec"] == int(r["sec"])
            assert math.isclose(
                float(r["time_s"]),
                raw.get("e2e_with_mp4_s", raw["e2e_s"]),
                abs_tol=0.01,
            )
        else:
            continue
        item = {
            k: r[k]
            for k in ("source", "group", "id", "scene", "gpu", "clock", "change")
        }
        link = (
            "../eval_rba_sparse/" + r["path"]
            if source == "B1"
            else "../results/" + r["id"] + ".json"
        )
        item.update(label=HIST[group], role=role, path=link)
        for k in (
            "time_s",
            "peak_gib",
            "mean_w",
            "per_gpu",
            "fps",
            "cost",
            "rate",
            "denoise_s",
        ):
            item[k] = float(r[k]) if r[k] else None
        for k in ("n", "frames", "sec", "target"):
            item[k] = int(r[k])
        yield item
    for r in read(A1 / "measurements.csv"):
        if (
            r["source"] != "new"
            or r["scene"] != "P02"
            or r["target"] != "720"
            or r["group"] not in ("H4", "HS", "HF", "M", "MD3", "MF")
        ):
            continue
        yield {
            "id": r["id"],
            "source": "A1",
            "group": r["group"],
            "label": HIST[r["group"]],
            "gpu": r["gpu"],
            "n": int(r["n"]),
            "scene": "P02",
            "sec": int(r["seconds"]),
            "target": int(r["target"]),
            "frames": int(r["frames"]),
            "time_s": float(r["time"]),
            "fps": float(r["throughput"]),
            "per_gpu": float(r["per_gpu"]),
            "peak_gib": float(r["peak"]),
            "mean_w": float(r["power"]),
            "cost": float(r["cost"]),
            "rate": 24 if r["group"].startswith("H") else 25,
            "role": "single",
            "clock": r["boundary"],
            "path": "../eval_complex_h3/" + r["link"],
        }


def quality(item):
    m, a, rel = item["motion"], item["audio"], item["metrics"]
    return {
        **{
            k: item[k]
            for k in (
                "id",
                "source",
                "group",
                "scene",
                "seconds",
                "reference",
                "frames",
                "time_s",
            )
        },
        **{
            k: rel.get(k)
            for k in (
                "psnr_db",
                "ssim",
                "lpips",
                "pcm_cos",
                "stft_cos",
                "snr_db",
                "audio_samples",
            )
        },
        **{
            k: m[k]
            for k in (
                "mean_flow_px_s",
                "p90_flow_px_s",
                "lap_var",
                "first_ssim",
                "compensated_mae",
                "flicker_pct",
            )
        },
        "rms_dbfs": a["rms_dbfs"],
    }


def summarize():
    rows = [parse(p) for p in sorted((HERE / "raw").glob("*.json"))]
    hist = list(history())
    quality_rows = [quality(load(p)) for p in sorted((HERE / "scores").glob("*.json"))]
    topology = {row["id"]: row["n"] for row in rows}
    for row in quality_rows:
        if row["source"] == HERE.name:
            row["n"] = topology[row["id"]]
        else:
            row["n"] = 4 if row["source"] == A1.name else 8
        row["main"] = row["source"] != HERE.name or row["n"] == 8
    table("measurements.csv", rows)
    table("history.csv", hist)
    table("quality.csv", quality_rows)
    selected = [r for r in rows + hist if r["role"] in ("repeat", "single")]
    for r in selected:
        assert math.isclose(
            cost(r["sec"], r["time_s"], r["n"]), r["cost"], abs_tol=0.01
        )
    index = {
        (r["group"], r["n"], r["sec"], r["target"]): r
        for r in rows
        if r["role"] == "repeat"
    }
    scaling = []
    for (g, n, sec, target), p in index.items():
        if n == 4 and (g, 8, sec, target) in index:
            q = index[g, 8, sec, target]
            speedup = p["time_s"] / q["time_s"]
            scaling.append(
                {
                    "group": g,
                    "sec": sec,
                    "target": target,
                    "t4": p["time_s"],
                    "t8": q["time_s"],
                    "per_gpu4": p["per_gpu"],
                    "per_gpu8": q["per_gpu"],
                    "speedup": speedup,
                    "efficiency": speedup / 2,
                    "id4": p["id"],
                    "id8": q["id"],
                }
            )
    table(
        "scaling.csv",
        scaling,
        [
            "group",
            "sec",
            "target",
            "t4",
            "t8",
            "per_gpu4",
            "per_gpu8",
            "speedup",
            "efficiency",
            "id4",
            "id8",
        ],
    )
    effects = []
    for (g, n, sec, target), p in index.items():
        for ctrl in {
            "F": ["B"],
            "T": ["F"],
            "W": ["T"],
            "G": ["T", "W", "B"],
            "Z": ["T"],
        }.get(g, ["T", "Z", "F", "B"] if g.startswith("S") else []):
            q = index.get((ctrl, n, sec, target))
            if q:
                effects.append(
                    {
                        "test": p["id"],
                        "control": q["id"],
                        "n": n,
                        "sec": sec,
                        "target": target,
                        "step_x": q["step_s"] / p["step_s"] if g != "G" else None,
                        "denoise_x": q["denoise_s"] / p["denoise_s"],
                        "e2e_x": q["time_s"] / p["time_s"],
                    }
                )
    table("effects.csv", effects)
    save(
        HERE / "data.json",
        {
            "lightx2v": UPSTREAM,
            "history": HISTORY,
            "price": USD,
            "measured": rows,
            "comparisons": selected,
            "expansion": scaling,
            "effects": effects,
            "quality": quality_rows,
        },
    )
    print(
        "new",
        len(rows),
        "comparison",
        len(selected),
        "quality",
        len(quality_rows),
        "4->8",
        len(scaling),
    )


if __name__ == "__main__":
    summarize()
