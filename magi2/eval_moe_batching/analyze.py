"""Recompute C1–C4 from raw outcomes, including incomplete and failed cells."""

import csv
import gzip
import itertools
import statistics
from collections import Counter, defaultdict

from baselines import historical, point, price, quantile
from check_env import HERE, save, sha
from kernels import layer_rows, replay_summary, trace_summary
from roofline import RIDGE, group_metrics, predict
from run import load, matrix

RAW = HERE / "raw"


def write_csv(name, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    if not fields:
        fields = {
            "scaling.csv": ["id", "group", "b", "first_s", "wall_s", "gain", "moe_ratio", "attn_ratio"],
            "concurrency.csv": [
                "wave",
                "group",
                "b",
                "requests",
                "wall_s",
                "p50_s",
                "p95_s",
                "cluster_s_h",
            ],
            "failures.csv": ["id", "group", "b", "repeat", "peak_gib", "error"],
        }.get(name, ["id"])
    with (HERE / name).open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def tabulate_steps(d, ranks):
    per_step = []
    for steps in zip(*(r["steps"] for r in ranks), strict=True):
        rank = max(range(4), key=lambda i: steps[i]["host_ms"])
        critical = steps[rank]
        ms = Counter(critical["ms"])
        i = critical["step"]
        assert all(s["step"] == i for s in steps)
        assert len({(s["full"], s["cached"], s["local_expert_calls"]) for s in steps}) == 1
        closed = sum(ms.values())
        assert abs(closed - critical["cuda_ms"]) < max(0.25, 0.001 * closed)
        per_step.append(
            {
                "id": d.name,
                "step": i,
                "critical_rank": rank,
                "phase": "cache" if critical["full"] < 40 else "early" if i < 2 else "steady",
                "step_ms": critical["host_ms"],
                "gpu_ms": critical["cuda_ms"],
                "attn_ms": ms["attention"],
                "ulysses_ms": ms["ulysses"],
                "router_ms": ms["router"],
                "ep_ms": ms["ep"],
                "moe_ms": ms["routed"],
                "aux_ms": ms["moe_aux"],
                "other_ms": ms["other"],
                "comm_ms": ms["ulysses"] + ms["ep"],
                "closure_pct": critical["closure_pct"],
                "full": critical["full"],
                "cached": critical["cached"],
                "routes": critical["local_expert_calls"],
                "ep_calls": critical["ep_a2a"],
                "ulysses_calls": critical["ulysses_a2a"],
                "tile_count": sum(critical["tiles"].values()),
            }
        )
    return per_step


def ingest(d):
    start, end = load(d / "begin.json"), load(d / "end.json")
    j = start["job"]
    assert d.name == j["id"]
    meter = load(d / "meter.json")
    assert sha(d / "nvml.csv.gz") == meter["sha256"]
    with gzip.open(d / "nvml.csv.gz", "rt") as f:
        assert sum(1 for _ in f) == meter["samples"] + 1
    ranks = [load(d / f"rank{r}.json") for r in range(4)]
    assert len({tuple(r["tokens_per_forward"]) for r in ranks}) == 1
    if j["kind"] == "native":
        assert len(ranks[0]["tokens_per_forward"]) == j["b"] * j["steps"]
        return None, []
    if j["kind"] in ("profile", "replay"):
        return None, []
    steps = tabulate_steps(d, ranks)
    assert len(steps) == j["steps"] == len(ranks[0]["tokens_per_forward"])
    layout = ranks[0]["layout"]
    assert not layout["cfg"] and layout["dit_batch"] == j["b"]
    assert sorted(layout["cu_seqlens"]) == layout["cu_seqlens"]
    assert len(layout["cu_seqlens"]) == j["b"] + 1
    assert all(n == layout["cu_seqlens"][-1] + layout["sp_pad"] for n in ranks[0]["tokens_per_forward"])
    assert all(s["closure_pct"] < 3 for s in steps), f"timing closure failed in {d.name}"
    video = load(d / "streams.json")
    assert len(start["requests"]) == len(video) == len(end["latency_s"]) == j["b"]
    frames = 0
    for req in start["requests"]:
        info = video[req["scene"]]
        assert int(info["audio"]["nb_read_frames"]) > 0 and info["audio"]["channels"] == 2
        assert int(info["video"]["nb_read_frames"]) == int(info["video"]["nb_frames"]) > 0
        assert info["crf"] == 18
        frames += int(info["video"]["nb_read_frames"])
    wall, seconds = end["wall_s"], j["b"] * j["seconds"]
    assert max(end["latency_s"]) == wall and abs(end["end"] - start["start"] - wall) < 1e-4
    stage = ranks[0]["stages_s"]
    encode = sum(
        stage.get(f"Magi2Base{name}Stage", 0.0) for name in ("TextEncoding", "Preparation", "Reference")
    )
    sparse = min(r["sol"]["sparse_calls"] for r in ranks)
    row = {
        **j,
        "frames": frames,
        "video_seconds": seconds,
        "wall_s": wall,
        "arrival": start["utc"],
        "finish": end["utc"],
        "latencies": end["latency_s"],
        "p50_s": quantile(end["latency_s"], 0.50),
        "p95_s": quantile(end["latency_s"], 0.95),
        "encode_s": encode,
        "denoise_s": stage["Magi2BaseDenoisingStage"],
        "decode_s": stage["Magi2BaseDecodingStage"],
        "mux_s": end["mux_s"],
        "video_s_wall_s": seconds / wall,
        "fps_gpu": frames / wall / 4,
        "peak_gib": max(meter["peak_gib"]),
        "mean_w": statistics.mean(meter["power_w"]),
        "kj_s": meter["gpu_j"] / (1000 * seconds),
        "rss_gib": meter["rss_gib"],
        "samples": meter["samples"],
        "gap_mean_ms": meter["mean_gap_ms"],
        "gap_max_ms": meter["max_gap_ms"],
        "tokens": layout["cu_seqlens"][-1],
        "pairs": layout["attn_pairs"],
        "sol_calls": sparse,
        "cached_calls": sum(s["cached"] for s in steps),
        "kv_modes": ",".join(sorted(set(ranks[0]["kv"]))),
        "max_closure_pct": max(s["closure_pct"] for s in steps),
        "moe_phase_ms": {
            k: sum(s["moe_ms"] for s in steps if s["phase"] == k) / len(steps)
            for k in ("early", "steady", "cache")
        },
        **price(4, wall, seconds),
    }
    for key in ("step", "attn", "ulysses", "ep", "router", "moe", "comm", "aux", "other"):
        row[key + "_ms"] = statistics.mean(s[key + "_ms"] for s in steps)
    return row, steps


def scaling(results, profiles):
    groups = defaultdict(dict)
    for row in results:
        if row["kind"] == "test":
            groups[row["group"], row["b"]][row["repeat"]] = row
    warm = []
    for (g, b), repeats in sorted(groups.items()):
        if len(repeats) != 2:
            continue
        row = repeats[1].copy()
        base = groups[g, 1][1]
        latencies = repeats[0]["latencies"] + repeats[1]["latencies"]
        row.update(
            first_s=repeats[0]["wall_s"],
            requests=len(latencies),
            both_p50_s=quantile(latencies, 0.5),
            both_p95_s=quantile(latencies, 0.95),
            gain=row["video_s_gpu_h"] / base["video_s_gpu_h"],
            moe_ratio=row["moe_ms"] / base["moe_ms"],
            attn_ratio=row["attn_ms"] / base["attn_ms"],
            step_ratio=row["step_ms"] / base["step_ms"],
        )
        tag = g.split("_s5")[0].split("_off")[0]
        if tag in profiles:
            ratio, gain = predict(profiles[tag], base, b)
            row.update(model_moe_ratio=ratio, model_step_gain=gain)
        warm.append(row)
    return warm


def initial_curve(results, profiles):
    """A warm-worker, one-pass series. Never count the neighbor change as a repeat."""
    rows = [
        r.copy()
        for r in results
        if not r.get("stable")
        and (r["kind"] == "packed" or (r["kind"] == "solo" and r["prompts"] == ["P02"]))
    ]
    for row in rows:
        row["requests"] = row["b"]
        row["both_p50_s"], row["both_p95_s"] = row["p50_s"], row["p95_s"]
        base = next((x for x in rows if x["group"] == row["group"] and x["b"] == 1), None)
        if base:
            row.update(
                gain=row["video_s_gpu_h"] / base["video_s_gpu_h"],
                moe_ratio=row["moe_ms"] / base["moe_ms"],
                attn_ratio=row["attn_ms"] / base["attn_ms"],
                step_ratio=row["step_ms"] / base["step_ms"],
            )
            tag = row["group"].removesuffix("_off")
            if tag in profiles:
                ratio, gain = predict(profiles[tag], base, row["b"])
                row.update(model_moe_ratio=ratio, model_step_gain=gain)
    return sorted(rows, key=lambda r: (r["group"], r["b"]))


def dual(results):
    waves = defaultdict(list)
    for row in results:
        if row["kind"] == "dp":
            waves[row["wave"]].append(row)
    for name, values in sorted(waves.items()):
        a, b = [[r for r in values if r["slot"] == slot] for slot in (0, 1)]
        if not a or len(a) != len(b):
            continue
        assert len({r["group"] for r in values}) == 1
        t0 = min(r["arrival"] for r in values)
        end = max(r["finish"] for r in values)
        ta, tb = [min(r["arrival"] for r in rows) for rows in (a, b)]
        ea, eb = [max(r["finish"] for r in rows) for rows in (a, b)]
        overlap = min(ea, eb) - max(ta, tb)
        assert overlap > 0
        latencies = [r["arrival"] - t0 + q for r in values for q in r["latencies"]]
        seconds = sum(r["video_seconds"] for r in values)
        assert len(latencies) >= 8 and len(latencies) <= 16
        yield {
            "wave": name,
            "b": values[0]["b"],
            "group": values[0]["group"],
            "seconds": values[0]["seconds"],
            "wall_s": end - t0,
            "latencies": latencies,
            "start_skew_ms": 1000 * abs(ta - tb),
            "overlap_s": overlap,
            "overlap_pct": 100 * overlap / (end - t0),
            "replica_s": [ea - ta, eb - tb],
            "per_batch_s": [r["wall_s"] for r in values],
            "p50_s": quantile(latencies, 0.5),
            "p95_s": quantile(latencies, 0.95),
            "requests": len(latencies),
            "video_seconds": seconds,
            "ids": [r["id"] for r in values],
            **price(8, end - t0, seconds),
        }


def failures(folder):
    info = load(folder / "failed.json")
    j = info["job"]
    m = load(folder / "meter.json")
    assert info["oom"] and any(r["oom"] for r in info["errors"])
    return {
        "id": j["id"],
        "group": j["group"],
        "b": j["b"],
        "repeat": j["repeat"],
        "kind": j["kind"],
        "samples": m["samples"],
        "peak_gib": max(m["peak_gib"]) if "peak_gib" in m else None,
        "max_reserved_gib": max(r["reserved"] for r in info["errors"]) / 2**30,
        "max_allocated_gib": max(r["allocated"] for r in info["errors"]) / 2**30,
        "error": next(r["reason"] for r in info["errors"] if r["oom"]),
    }


def serving_points(warm, streams):
    scores = load(HERE / "serving_quality.json") if (HERE / "serving_quality.json").exists() else {}
    for x in warm:
        score = scores.get(x["id"], {})
        yield point(
            "Track C · GB200",
            x["group"],
            "mixed prompts · hot" if x["kind"] == "test" else "540p · one pass",
            4,
            x["seconds"],
            x["wall_s"],
            x["latencies"],
            x["dir"],
            "1280×720/25" if x["res"] == 720 else "896×512/12.5",
            lpips=score.get("lpips"),
            ref=score.get("reference"),
            b=x["b"],
            rank="hot" if x["kind"] == "test" else "one pass",
            boundary="prepared requests to last mux, media on shared storage",
        )
    for stream in streams:
        yield point(
            "Track C · GB200",
            stream["group"],
            stream["wave"],
            8,
            stream["seconds"],
            stream["wall_s"],
            stream["latencies"],
            "concurrency.json",
            "1280×720/25",
            b=stream["b"],
            dp=2,
            boundary="common burst to last mux",
            rank="stream",
        )


def main():
    results, all_steps, profiles, failed = [], [], {}, []
    cases, kernels, layers, replay, excluded = [], [], [], [], []
    for d in sorted(RAW.iterdir()):
        if not (d / "meter.json").exists():
            continue
        if (d / "failed.json").exists():
            if load(d / "failed.json")["oom"]:
                failed.append(failures(d))
            else:
                excluded.append(d.name)
            continue
        j = load(d / "begin.json")["job"]
        assert (d / "complete.json").exists()
        row, steps = ingest(d)
        if j["kind"] == "profile":
            tag = j["group"].removesuffix("_off")
            profiles[tag] = {str(i): group_metrics(d, i, j["precision"]) for i in (1, 4)}
            kernels.append(trace_summary(d))
            layers.extend(layer_rows(d))
            for step in ("1", "4"):
                v = profiles[tag][step]
                cases.append(
                    {
                        "case": tag,
                        "step": step,
                        **v["all"],
                        "low_model_pct": v["model_pct"],
                        "video_peak_abs": v["peak_abs_v"],
                        **{f"moe_ratio_B{k}": y for k, y in v["ratios"].items()},
                    }
                )
        if j["kind"] == "replay":
            replay.extend(replay_summary(d))
        if row is not None:
            results.append(row)
            all_steps.extend(steps)
    warm = scaling(results, profiles)
    initial = initial_curve(results, profiles)
    streams = list(dual(results))
    cost = list(historical()) + list(serving_points(warm + initial, streams))
    limits = []
    for group in sorted(
        {
            j["group"]
            for tier, lean in (("fp8", False), ("mixed", False), ("mixed", True))
            for j in matrix(tier, lean)
        }
    ):
        ok = [x["b"] for x in warm if x["group"] == group]
        oom = [x["b"] for x in failed if x["group"] == group and x["kind"] == "test"]
        best = max((x for x in warm if x["group"] == group), key=lambda x: x["video_s_gpu_h"], default={})
        upper, lower = min(oom, default=None), max(ok, default=0)
        limits.append(
            {
                "group": group,
                "tested": " ".join(map(str, sorted(ok))),
                "largest": lower or None,
                "first_oom": upper,
                "adjacent": upper == lower + 1,
                "opt": best.get("b"),
            }
        )
    save(HERE / "roofline.json", {"weight_only_ridge": RIDGE, "cases": profiles})
    save(HERE / "measurements.json", results)
    save(HERE / "scaling.json", warm)
    save(HERE / "initial.json", initial)
    save(HERE / "kernels.json", kernels)
    save(HERE / "replay.json", replay)
    save(HERE / "concurrency.json", streams)
    save(HERE / "cost.json", cost)
    for name, rows in (
        ("measurements", results),
        ("steps", all_steps),
        ("scaling", warm),
        ("initial", initial),
        ("layers", layers),
        ("distributions", cases),
        ("cost", cost),
        ("failures", failed),
        ("limits", limits),
        ("concurrency", streams),
    ):
        write_csv(f"{name}.csv", rows)
    print(
        len(profiles),
        "profiles,",
        len(warm),
        "hot pairs,",
        len(failed),
        "OOMs,",
        len(streams),
        "bursts",
        excluded,
    )
    for group, configs in itertools.groupby(warm, key=lambda x: x["group"]):
        print(
            group,
            [
                (x["b"], round(x["video_s_gpu_h"], 2), round(x["gain"], 3), round(x["moe_ratio"], 3))
                for x in configs
            ],
        )


if __name__ == "__main__":
    main()
