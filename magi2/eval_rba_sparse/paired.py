"""Pair by prompt and duration; resample scenes, never decoded frames."""

from collections import defaultdict
from statistics import mean, median

import numpy as np

from corpus import HERE, key, load, native_records
from measure import CONFIG, save

METRICS = ("psnr_db", "ssim", "lpips", "pcm_cos", "stft_cos", "snr_db", "flow")


def describe(rows):
    return {
        "n": len(rows),
        "median": {
            m: median(r[m] for r in rows if r[m] is not None)
            for m in ("time_s", *METRICS)
            if any(r[m] is not None for r in rows)
        },
    }


def comparison(a, b):
    rows = sorted(set(a) & set(b))
    summary = {}
    for m in METRICS:
        diffs = {i: a[i][m] - b[i][m] for i in rows if None not in (a[i][m], b[i][m])}
        if not diffs:
            continue
        per_scene = defaultdict(list)
        for (scene, _), value in diffs.items():
            per_scene[scene].append(value)
        means = [mean(items) for items in per_scene.values()]
        draws = (
            np.random.default_rng(42)
            .choice(means, size=(10000, len(means)), replace=True)
            .mean(axis=1)
        )
        summary[m] = {
            "pairs": len(diffs),
            "scenes": len(means),
            "higher": sum(d > 0 for d in diffs.values()),
            "lower": sum(d < 0 for d in diffs.values()),
            "mean_scene_delta": mean(means),
            "interval95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "differences": {f"{s}_{t}": v for (s, t), v in diffs.items()},
        }
    return summary


def main():
    data = load(HERE / "data.json")
    paired = defaultdict(dict)
    for q in data["quality"]:
        paired[q["group"], q["ref_group"]][q["scene"], q["sec"]] = q
    for group in ("D", "H", "P", "S4B", "ON", "O", "S", "SF", "SU", "A1MD3", "A1M"):
        for s, sec in CONFIG["panel"]:
            k = key(group, s, sec)
            f = HERE / "scores" / (k + ".json")
            if f.is_file():
                motion = load(f)["motion"]
                paired[group, "motion"][s, sec] = {
                    "flow": motion["mean_flow_px_s"],
                    "flicker": motion["flicker_pct"],
                    "affine": motion["affine_px_s"],
                    "sharpness": motion["lap_var"],
                }
    out = {
        "note": "Per-clip medians; contrasts are left minus right per prompt, averaged within scene, then "
        "equally across scenes. 10,000 scene bootstrap draws, seed 42. One seed per clip; not a human preference CI.",
        "groups": {},
        "contrast": {},
        "repeats": [],
    }
    for (g, ref), scores in paired.items():
        if ref == "motion":
            continue
        out["groups"][f"{g}:{ref}"] = {
            length: describe(
                [r for (_, t), r in scores.items() if not limit or t == limit]
            )
            for length, limit in [("5s", 5), ("10s", 10), ("all", 0)]
        }
    for a, b, ref in [
        ("P", "H", "D"),
        ("P", "S4B", "D"),
        ("P", "S4B", "S"),
        ("P", "S4B", "O"),
        ("H", "S4B", "D"),
        ("H", "S4B", "S"),
        ("H", "S4B", "O"),
        ("P", "A1MD3", "D"),
        ("P", "A1MD3", "A1M"),
        ("P", "ON", "D"),
        ("P", "ON", "O"),
        ("H", "ON", "O"),
        ("P", "SF", "S"),
        ("P", "SU", "S"),
        ("SU", "SF", "S"),
    ]:
        if (a, ref) in paired and (b, ref) in paired:
            out["contrast"][f"{a}-{b}:{ref}"] = comparison(
                paired[a, ref], paired[b, ref]
            )
    out["motion"] = {
        g: {f"{s}_{t}": v for (s, t), v in points.items()}
        for (g, ref), points in paired.items()
        if ref == "motion"
    }
    records = {r["id"]: r for r in native_records()}
    for k, item in records.items():
        if first := item.get("repeat_of"):
            prev = records[first]
            assert prev["run"] == item["run"], (k, first)
            assert prev["tick"][1] < item["tick"][0]
            assert all(
                item[f] == prev[f]
                for f in ("seconds", "size", "fps", "prompt_sha256", "seed", "steps")
            )
            out["repeats"].append(
                {
                    "first": first,
                    "repeat": k,
                    "same_process": prev["run"] == item["run"],
                    "first_s": prev["e2e_s"],
                    "repeat_s": item["e2e_s"],
                    "mp4_equal": item["streams"]["sha256"] == prev["streams"]["sha256"],
                    **{
                        f"{what}_equal": (
                            item["evidence"][field] == prev["evidence"][field]
                            if field in item["evidence"] and field in prev["evidence"]
                            else None
                        )
                        for what, field in (
                            ("rgb", "rgb_sha256"),
                            ("pcm", "pcm_sha256"),
                        )
                    },
                }
            )
    save(HERE / "paired.json", out)
    print({k: v["all"]["n"] for k, v in out["groups"].items()})


if __name__ == "__main__":
    main()
