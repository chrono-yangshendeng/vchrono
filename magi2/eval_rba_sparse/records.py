"""Publish primary, repeat, historical, and external observations without imputation."""

import csv
import math
import statistics

from corpus import A1, LABEL, MAGI, entry, history_index, link, load, native_records
from measure import CONFIG, HERE, save

RATE = 5


def point(
    k,
    group,
    label,
    source,
    device,
    n,
    scene,
    sec,
    size,
    frames,
    t,
    peak,
    watts,
    path,
    clock,
    *,
    boundary="e2e",
    peak_type="NVML",
    **kw,
):
    fps = frames / t if frames and boundary != "denoise_only" else None
    return {
        "id": k,
        "group": group,
        "label": label,
        "source": source,
        "gpu": device,
        "n": n,
        "scene": scene,
        "sec": sec,
        "target": size,
        "frames": frames,
        "time_s": t,
        "fps": fps,
        "per_gpu": fps / n if fps else None,
        "peak_gib": peak,
        "mean_w": watts,
        "cost": t * n * RATE / (60 * sec) if fps else None,
        "peak_type": peak_type if peak else None,
        "clock": clock,
        "boundary": boundary,
        "path": path,
        **kw,
    }


def primary():
    for r in native_records():
        g = r["group"]
        p = CONFIG["profiles"][g]
        n = p["n"]
        v = r["streams"]["video"]
        hw = r["nvml"]
        ev = r["evidence"]
        ranks = ev.get("ranks") or [{}]
        rank = ranks[0]
        calls = rank.get("calls", {})
        cache = rank.get("cache", {})
        stages = r["stages"]
        keep = ev.get("resident", p.get("resident"))
        change = []
        if g == "P15":
            change.append("KKT 4096")
        if (
            r["seconds"] == 15
            and rank.get("port", "").endswith("-32k")
            and calls.get("ap_gatedirect")
        ):
            change.append("gate 32k")
        if keep != p.get("resident"):
            change.append(f"R{keep}")
        if ev.get("decode_reserved_bytes"):
            change.append("解码前回收")
        if calls.get("fi_tiles"):
            change.append("FI 114688 行")
        clock = (
            "POST 至完成，含 HTTP/轮询与封装，不含取文件"
            if p["engine"] == "sglang"
            else "同步 forward 至本地 MP4 写毕，不含共享盘复制"
        )
        device = "GB200" if g in ("R4G", "S4G") else "B200-R"
        yield point(
            r["id"],
            g,
            " · ".join([LABEL[g], *change]),
            "B1",
            device,
            n,
            r["scene"],
            r["seconds"],
            r["size"],
            int(v["nb_read_frames"]),
            r["e2e_s"],
            hw["peak_gib"],
            hw["mean_w"],
            "raw/" + r["id"] + ".json",
            clock,
            repeat=r.get("repeat_of"),
            prime=r.get("prime_of"),
            port=rank.get("port", p.get("port")),
            resident=keep,
            change=" / ".join(change),
            width=v["width"],
            height=v["height"],
            rate=r["fps"],
            seed=r["seed"],
            run=r["run"],
            sha256=r["streams"]["sha256"],
            input=r["input"],
            crf=r["streams"]["crf"],
            samples=hw["samples"],
            mean_gap_ms=hw["mean_gap_ms"],
            max_gap_ms=hw["max_gap_ms"],
            gaps_gt150=hw["gaps_gt150"],
            rss_gib=hw["rss_sum_peak_gib"],
            pipeline_s=stages.get("pipeline_s"),
            mux_s=stages.get("mux_s"),
            denoise_s=stages.get("denoise_s", stages.get("Magi2BaseDenoisingStage")),
            encode_s=stages.get("encode_s", stages.get("Magi2BaseTextEncodingStage")),
            decode_s=stages.get(
                "decode_s",
                stages.get(
                    "Magi2BaseDecodingStage",
                    sum(stages.get(x, 0) for x in ("video_decode_s", "audio_decode_s"))
                    or None,
                ),
            ),
            resolved=rank.get("resolved"),
            flashinfer=calls.get("flashinfer"),
            fi_tiles=calls.get("fi_tiles"),
            fi_tile_tokens=rank.get("fi_tile_tokens")
            if calls.get("fi_tiles")
            else None,
            sol_calls=sum(ev["sol_by_step"]["0"])
            if ev.get("sol_by_step")
            else calls.get("sol"),
            stage_clock=ev.get("stage_clock", "rank 0 CUDA events"),
            v5_calls=calls.get("v5_calls", 0),
            donated_rows=sum(x.get("calls", {}).get("donated_rows", 0) for x in ranks),
            long_neon=calls.get("long_neon", 0),
            tiled=calls.get("tiled_experts", 0),
            hits=len(cache.get("cache_dit_hits", [])),
            sparse_calls=rank.get("sparse", {}).get("sparse_calls", 0),
            kv_gib=cache["peak_cache_bytes"] / 2**30 if cache else None,
            valid_tokens=rank.get("valid"),
            video_tokens=rank.get("V"),
            torch_alloc_gib=max((x.get("alloc_gib", 0) for x in ranks), default=0)
            or None,
        )


def concurrent():
    path = HERE / "dual/summary.json"
    if not path.exists():
        return
    for r in load(path):
        jobs = [
            load(path.parent / str(i) / "raw" / (r["request"] + ".json"))
            for i in (0, 1)
        ]
        assert [j["run"] for j in jobs] == r["runs"]
        assert math.isclose(r["frames"] / r["wall_s"], r["fps"])
        row = point(
            "dual_" + r["request"],
            "dual",
            "SG Mixed · 2×4 同发",
            "dual",
            "B200-R",
            8,
            "P02",
            r["sec"],
            720,
            r["frames"],
            r["wall_s"],
            r["peak_gib"],
            statistics.mean(j["nvml"]["mean_w"] for j in jobs),
            "dual/summary.json",
            "两请求同步发出至最后完成，帧数为总和，单价按两条分摊",
            boundary="pair",
            outputs=2,
            start_skew_ms=r["start_skew_ms"],
            rate=25,
        )
        row["cost"] /= row["outputs"]
        yield row


def historical():
    for k, r in history_index().items():
        label = LABEL.get("A1" + r["group"])
        if not label or r["source"] != "new" or r["target"] != "720":
            continue
        if (
            r["scene"] != "P02"
            and [r["scene"], int(r["seconds"])] not in CONFIG["panel"]
        ):
            continue
        f = A1 / "raw" / (k + ".json")
        meta = load(f)
        v = meta["streams"]["video"]
        assert (
            meta["e2e_s"] == float(r["time"])
            and meta["streams"]["sha256"] == r["file_sha256"]
        )
        yield point(
            "A1" + k,
            "A1" + r["group"],
            label,
            "A1",
            "GB200",
            int(r["n"]),
            r["scene"],
            int(r["seconds"]),
            720,
            int(r["frames"]),
            float(r["time"]),
            float(r["peak"]),
            float(r["power"]),
            link(f),
            r["boundary"],
            width=v["width"],
            height=v["height"],
            rate=24 if r["group"].startswith("H") else 25,
            sha256=r["file_sha256"],
        )
    patterns = {
        "R20": ("om_4g_bf16_u4_r20_720p_{}s", "Omni R20"),
        "FP8": ("sg_4g_fp8_u4_720p_{}s_dense", "SG FP8"),
        "D3": ("sg_4g_nvfp4_sol_720p_{}s_s5", "SG Mixed D3 S5"),
    }
    mapping = {
        fmt.format(t): (group, label)
        for group, (fmt, label) in patterns.items()
        for t in (2, 5, 10, 15)
    }
    for r in load(MAGI / "summary_measured.json")["ok"]:
        if r["case_id"] not in mapping:
            continue
        k = r["case_id"]
        group, label = mapping[k]
        f = MAGI / "results" / (k + ".json")
        raw = load(f)
        assert raw["status"] == "ok" and r["e2e_s"] == raw["e2e_s"]
        yield point(
            k,
            group,
            "首轮 · " + label,
            "first",
            "GB200",
            4,
            "standard",
            r["sec"],
            720,
            int(raw["media"]["video"]["nb_frames"]),
            raw.get("e2e_with_mp4_s", raw["e2e_s"]),
            r["vram_gib"],
            r["power_w"],
            link(f),
            "标准样例，计封装",
            rate=25,
        )
    for group, prefix in [
        ("A1M", "01_lossless_bf16_vllm_r20"),
        ("A1MD3", "06_nvfp4_mixed_sol_s5_sglang"),
    ]:
        f = MAGI / "compare_videos" / (prefix + ".json")
        yield point(
            group + "_WOK_10s_720",
            group,
            "夜市 · " + LABEL[group].split(" · ")[1],
            "first",
            "GB200",
            4,
            "WOK",
            10,
            720,
            250,
            load(f)["e2e_s"],
            None,
            None,
            link(f),
            "不含封装" if group == "A1M" else "计封装",
            boundary="pipeline" if group == "A1M" else "e2e",
            rate=25,
        )
    h3 = MAGI.parent / "minimax-h3/benchmarks/results/gb200_e"
    for suffix in ("u4", "u4_10s", "u4_15s", "u8", "u4_both_5s", "u4_both_10s"):
        f = h3 / f"gb200_e_sg_{suffix}.json"
        r = load(f)
        c, m = r["config"], r["metrics"]
        assert c["dp"] == c["concurrency"] == 1 and all(
            x["steps"] == 49 for x in r["requests"]
        )
        n = c["total_gpus"]
        assert math.isclose(
            m["total_fps"], c["frames"] / m["e2e_latency_s"], rel_tol=0.001
        )
        label = "H3 SubBlock + Cache" if "both" in suffix else "H3 BF16"
        yield point(
            r["id"],
            "oldHS" if "both" in suffix else "oldH" + str(n),
            label,
            "gb200_e",
            "GB200",
            n,
            "three prompts",
            c["duration_sec"],
            c["height"],
            c["frames"],
            m["e2e_latency_s"],
            m["timed_vram_gib"],
            m["gpu_power_avg_w"],
            link(f),
            f"FIFO {len(r['requests'])} 请求均值，含 MP4",
            rate=24,
            width=c["width"],
            height=c["height"],
        )


def published():
    refs = load(HERE / "external.json")
    for i, r in enumerate(refs["points"]):
        mode = r["boundary"]
        src = r["source"]
        yield point(
            f"public_{i}",
            f"ext{i}",
            r["label"],
            "external",
            "B300",
            r["n"],
            "public",
            r["seconds"],
            720,
            r["frames"],
            r["time"],
            r["peak"],
            None,
            refs["sources"][src],
            "仅去噪，RBA 报告" if mode == "denoise_only" else refs["notes"][src],
            boundary=mode,
            peak_type="reported" if src == "rba" else "allocated",
            rate=25,
        )


def quality(points):
    by_id = {p["id"]: p for p in points}
    results = []
    for f in sorted((HERE / "scores").glob("*.json")):
        data = load(f)
        k = data["id"]
        row = entry(k)
        assert row["streams"]["sha256"] == data["sha256"]
        m = data["motion"]
        for ref, val in data["refs"].items():
            assert entry(ref)["streams"]["sha256"] == val["sha256"]
            results.append(
                {
                    "id": k,
                    "group": row["group"],
                    "scene": row["scene"],
                    "sec": row["seconds"],
                    "reference": ref,
                    "ref_group": ref.split("_")[0],
                    "time_s": by_id[k]["time_s"],
                    "flow": m["mean_flow_px_s"],
                    "p90_flow": m["p90_flow_px_s"],
                    "laplacian": m["lap_var"],
                    "flicker": m["flicker_pct"],
                    "rms_dbfs": data["audio"]["rms_dbfs"],
                    **{
                        name: val[name]
                        for name in (
                            "psnr_db",
                            "ssim",
                            "lpips",
                            "pcm_cos",
                            "stft_cos",
                            "snr_db",
                            "common_frames",
                            "audio_samples",
                        )
                    },
                }
            )
    return results


def exactness():
    result = []
    for g, h in [("D", "V"), ("StockD", "StockV"), ("StockD", "D")]:
        for x in native_records():
            if x["group"] != g or (x["scene"] != "P02" and not x.get("velocity_audit")):
                continue
            k = h + x["id"][len(g) :]
            if not (HERE / "raw" / (k + ".json")).exists():
                continue
            y = entry(k)
            a, b = x["evidence"], y["evidence"]
            assert x["prompt_sha256"] == y["prompt_sha256"] and x["seed"] == y["seed"]
            v = [
                i
                for i, (l, r) in enumerate(
                    zip(a["velocity_hashes"], b["velocity_hashes"], strict=True)
                )
                if l != r
            ]
            result.append(
                {
                    "left": x["id"],
                    "right": k,
                    "step_hash_count": len(a["velocity_hashes"]),
                    "different_steps": v,
                    "rgb_equal": a["rgb_sha256"] == b["rgb_sha256"],
                    "pcm_equal": a["pcm_sha256"] == b["pcm_sha256"],
                    "mp4_equal": x["streams"]["sha256"] == y["streams"]["sha256"],
                    "time_saved_pct": 100 * (1 - y["e2e_s"] / x["e2e_s"]),
                    "denoise_saved_pct": 100
                    * (1 - y["stages"]["denoise_s"] / x["stages"]["denoise_s"]),
                }
            )
    return result


def write(path, items):
    fields = list(dict.fromkeys(k for row in items for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def main():
    rows = [*primary(), *concurrent(), *historical(), *published()]
    assert len({r["id"] for r in rows}) == len(rows)
    scores = quality(rows)
    write(HERE / "measurements.csv", rows)
    write(HERE / "quality.csv", scores)
    stable = [r for r in rows if r["source"] == "B1"]
    groups = sorted({r["group"] for r in stable})
    summary = {
        "count": len(stable),
        "frames": sum(r["frames"] for r in stable),
        "samples": sum(r["samples"] for r in stable),
        "median_request_mean_gap_ms": statistics.median(
            r["mean_gap_ms"] for r in stable
        ),
        "max_gap_ms": max(r["max_gap_ms"] for r in stable),
        "gaps_gt150": sum(r["gaps_gt150"] for r in stable),
        "timed_gpu_h": sum(r["time_s"] * r["n"] for r in stable) / 3600,
        "exactness": exactness(),
        "groups": {},
    }
    for g in groups:
        obs = [r for r in stable if r["group"] == g]
        summary["groups"][g] = {
            "n": len(obs),
            "p02": {r["id"]: round(r["time_s"], 3) for r in obs if r["scene"] == "P02"},
            "median_gap_ms": statistics.median(r["mean_gap_ms"] for r in obs),
        }
    save(HERE / "summary.json", summary)
    save(
        HERE / "data.json",
        {"rows": rows, "quality": scores, "unit_price": RATE, "summary": summary},
    )
    print(
        len(stable),
        "new,",
        len(rows) - len(stable),
        "context,",
        len(scores),
        "quality pairs",
    )


if __name__ == "__main__":
    main()
