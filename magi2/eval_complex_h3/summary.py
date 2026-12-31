"""Reduce at the request/scene level, never by pooling frames across videos."""

from collections import Counter
from statistics import mean, median

from experiment import DEEP, MAIN
from rate import PAIRS, tally, verdict

BENCH = ("M", "MF", "MD3", "H1", "H2", "H4", "HF", "HS")


def median_of(rows, key):
    values = [v[key] for v in rows if v[key] is not None]
    return round(median(values), 5) if values else None


def summarize(data):
    measured = {p["id"]: p for p in data["records"] if p["source"] == "new"}
    historical = {(p["group"], p["seconds"]): p for p in data["records"] if p["source"] == "historical"}
    ratings = data["analysis"]["ratings"]
    quality = data["quality"]
    worst = max(measured.values(), key=lambda p: p["max_gap"])
    result = {
        "unit": "One native request per point. Panel medians are over scenes. Visual scores are a single "
        "label-masked AI inspection. Peaks are nonsemantic proxies, never phoneme-alignment scores.",
        "panels": {},
        "historical_checks": {},
        "scaling": {},
        "sampling": {
            "target_ms": 100,
            "requests": len(measured),
            "samples": sum(p["samples"] for p in measured.values()),
            "within_request_intervals": sum(p["samples"] - 1 for p in measured.values()),
            "over_150ms": sum(p["gaps_over_150ms"] for p in measured.values()),
            "over_500ms": sum(p["gaps_over_500ms"] for p in measured.values()),
            "max_gap_ms": worst["max_gap"],
            "max_gap_id": worst["id"],
        },
    }
    for seconds, scenes in [(5, [f"P{i:02}" for i in range(1, 13)]), (10, DEEP)]:
        ids = [f"{s}_{seconds}s" for s in scenes]
        disputed = set(data["analysis"].get("findings", {}).get("corrections", {})).intersection(ids)
        panel = {
            "n": len(ids),
            "profiles": {},
            "screen": {},
            "sensitivity": {},
            "excluded_on_reinspection": sorted(disputed),
            "without_disputed_panels": {},
        }
        result["panels"][str(seconds)] = panel
        reviews = [ratings["panels"][scene] for scene in ids]
        for group in MAIN:
            keys = [f"{group}_{scene}_720" for scene in ids]
            scores = [quality[k] for k in keys]
            video = [q["video"] for q in scores]
            audio = [q["audio"] for q in scores]
            rel = [q["relative"] for q in scores if q["relative"]]
            cues = [cue for score in scores for cue in score["cue_candidates"]]
            av = [abs(c["audio_minus_motion_ms"]) for c in cues if c["audio_minus_motion_ms"] is not None]
            marks = [r["ratings"][group]["scores"] for r in reviews]
            panel["profiles"][group] = {
                "video": {
                    k: median_of(video, k)
                    for k in (
                        "mean_flow_px_s",
                        "affine_px_s",
                        "affine_valid_pct",
                        "near_static_pct",
                        "lap_var",
                        "mean_abs_delta",
                        "compensated_mae",
                        "flicker_pct",
                        "first_ssim",
                    )
                },
                "audio": {k: median_of(audio, k) for k in ("rms_dbfs", "peak_dbfs", "quiet_pct")},
                "events": {
                    "targets": len(cues),
                    "paired": len(av),
                    "median_abs_ms_paired_only": median(av) if av else None,
                },
                "similarity": {
                    k: median_of(rel, k) for k in ("psnr_db", "ssim", "pcm_cos", "stft_cos", "snr_db")
                }
                if rel
                else None,
                "mean_visual_total": round(mean(map(sum, marks)), 4),
                "mean_visual_axes": [round(mean(axis), 4) for axis in zip(*marks)],
                "mean_cost": round(mean(measured[k]["cost"] for k in keys), 5),
                "mean_s": round(mean(measured[k]["time"] for k in keys), 4),
            }
        for name, (left, right) in PAIRS.items():
            deltas = [r["comparisons"][name]["diff"] for r in reviews]
            # Show sensitivity to tie convention without replacing the fixed primary rule.
            panel["sensitivity"][name] = {
                str(required): tally(verdict(d, required - 1) for d in deltas) for required in [1, 2, 3]
            }
            # Do not substitute a new unblinded grade for an ambiguous first impression.
            panel["without_disputed_panels"][name] = tally(
                verdict(delta) for scene, delta in zip(ids, deltas) if scene not in disputed
            )
            if not name.endswith("_delta"):
                continue
            flags = {
                scene: quality[f"{left}_{scene}_720"]["review"]
                for scene in ids
                if quality[f"{left}_{scene}_720"]["review"]
            }
            lower = {
                scene: [
                    axis
                    for axis, a, b in zip(
                        ratings["axes"], row["ratings"][left]["scores"], row["ratings"][right]["scores"]
                    )
                    if a < b
                ]
                for scene, row in zip(ids, reviews)
            }
            losses = [k for k, v in zip(ids, deltas) if verdict(v) == "L"]
            panel["screen"][left] = {
                "relative_to": right,
                "quantitative_flags": flags,
                "flag_counts": dict(Counter(reason for items in flags.values() for reason in items)),
                "lower_visual_axes": {k: axes for k, axes in lower.items() if axes},
                "visual_losses": losses,
                "unflagged_losses": [k for k in losses if k not in flags],
                "unflagged_axis_drops": [k for k, v in lower.items() if v and k not in flags],
            }
    for sec in [5, 10, 15]:
        for group in BENCH:
            key = f"{group}_P02_{sec}s_720"
            if key not in measured:
                continue
            p = measured[key]
            if group in ("H1", "H2", "H4") and f"H1_P02_{sec}s_720" in measured:
                speedup = measured[f"H1_P02_{sec}s_720"]["time"] / p["time"]
                result["scaling"][key] = {
                    "vs_1_gpu": round(speedup, 5),
                    "efficiency": round(speedup / p["n"], 5),
                }
            ref = historical.get((group, sec))
            if not ref:
                continue
            control = measured.get(f"{group}_P02_{sec}s_{ref['target']}")
            if not control or control["shape"] != ref["shape"]:
                continue
            result["historical_checks"][control["id"]] = {
                "reference": ref["id"],
                "old_s": ref["time"],
                "new_s": control["time"],
                "pct": round(100 * (control["time"] / ref["time"] - 1), 3),
            }
    return result
