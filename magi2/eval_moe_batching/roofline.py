"""Conditional resource model, not a counter for HBM reads or individual expert durations."""

import numpy as np

from check_env import HERE
from run import load

D, I = 512, 2048
FLOPS = 6 * D * I
BW = 8e12
# GB200 NVL72 datasheet: divide rack peak by 72, remove structured sparsity.
# W4A16 uses the BF16 compute ceiling and packed FP4 weight traffic.
RATES = {"bf16": 2.5e15, "fp8": 5e15, "w4a4": 10e15, "w4a16": 2.5e15}
WEIGHTS = {
    "bf16": 3 * D * I * 2,
    "fp8": 3 * D * I + (2 * I + D) * 4,  # E4M3 + FP32 scale per row
    "w4a4": 3 * D * I * 9 / 16 + 8,  # packed nibbles, UE4M3 per 16, two FP32 scales
    "w4a16": 3 * D * I * 9 / 16 + 8,
}
RIDGE = {k: b * RATES[k] / (BW * FLOPS) for k, b in WEIGHTS.items()}


def describe(x, fmt):
    flat = x.ravel()
    assert np.all(flat >= 0)
    percentiles = (10, 25, 50, 75, 90, 99, 100)
    values = np.percentile(flat, percentiles, method="inverted_cdf")
    low = flat < RIDGE[fmt]
    active = flat > 0
    return {
        "n": len(flat),
        "mean": float(flat.mean()),
        **{f"p{p}" if p < 100 else "max": int(v) for p, v in zip(percentiles, values)},
        "max_over_p50": float(values[-1] / values[2]) if values[2] else None,
        "zero_pct": float((~active).mean() * 100),
        "format": fmt,
        "ridge": RIDGE[fmt],
        "below_pct": float(low.mean() * 100),
        "active_below_pct": float((active & low).mean() * 100),
        "below_assignments_pct": float(100 * flat[low].sum() / flat.sum()),
    }


def resource_time(x, fmt, b=1):
    # One compulsory weight sweep per active expert. No scale-sharing benefit
    # for activation traffic, no padding, no repeated tiles. Optimistic.
    return np.maximum((x > 0) * (WEIGHTS[fmt] / BW), x * (b * FLOPS / RATES[fmt]))


def buckets(counts, elapsed_ms, fmt):
    """One time budget per rank and layer, distributed by local roofline work.

    Also bound below-ridge attribution without pretending CUDA events separate
    experts inside a fused kernel. Entirely-low groups are observed lower bounds.
    """
    lo = (counts > 0) & (counts < RIDGE[fmt])
    hi = counts >= RIDGE[fmt]
    axes = (-1, -2)
    work = resource_time(counts, fmt)
    free = work.sum(axis=axes)
    assert (free > 0).all() and free.shape == elapsed_ms.shape
    estimates = (work * lo).sum(axis=axes) / free
    result = {
        "low_ms_min": float(elapsed_ms[~hi.any(axis=axes)].sum()),
        "low_ms_max": float(elapsed_ms[lo.any(axis=axes)].sum()),
        "low_ms_model": float((elapsed_ms * estimates).sum()),
        "elapsed_ms": float(elapsed_ms.sum()),
    }
    for b in (2, 4, 8):
        scaled = resource_time(counts, fmt, b).sum(axis=axes)
        result[f"scaled_ms_b{b}"] = float((elapsed_ms * scaled / free).sum())
    return result


def group_metrics(folder, step, mode):
    ranks = [load(folder / f"rank{r}.json") for r in range(4)]
    v, other, peak = [], [], []
    for r in range(4):
        with np.load(folder / f"counts-{step}-r{r}.npz") as data:
            assert data["layers"].tolist() == list(range(2, 38))
            v.append(data["video"])
            other.append(data["nonvideo"])
            peak.append(float(data["video_amax"].max()))
    video = np.stack(v)
    tail = np.stack(other)
    all_rows = video + tail
    assert all_rows.shape == (4, 36, 4, 256)
    assert np.all(all_rows.sum(axis=-1) == ranks[0]["layout"]["cu_seqlens"][-1] * 8)
    events = [r["steps"][step] for r in ranks]
    # Do not use rank 0 (CUPTI tracing) as the production time reference.
    full = np.array([s["routed_layer_ms"] for s in events])
    if mode == "mixed" and step >= 2:
        slices = {
            key: np.array([[ms for name, ms in s["mixed_subcalls"] if name == key] for s in events])
            for key in ("video", "tail")
        }
        assert slices["video"].shape == slices["tail"].shape == full.shape == (4, 36)
        groups = [("video", video, "w4a4", slices["video"]), ("nonvideo", tail, "w4a16", slices["tail"])]
        fmt = "w4a4"
    else:
        fmt = "w4a16" if mode == "mixed" else "fp8"
        groups = [("all", all_rows, fmt, full)]
    out = {
        "all": describe(all_rows, fmt),
        "by_modality": {},
        "step": step,
        "peak_abs_v": max(peak),
        "by_dtype": {k: describe(all_rows, k) for k in RATES},
        "source": str(folder.relative_to(HERE)),
        "tokens": ranks[0]["layout"],
    }
    totals = {}
    for tag, x, dtype, t in groups:
        times = buckets(x, t, dtype)
        out["by_modality"][tag] = {**describe(x, dtype), **times}
        for k, value in times.items():
            totals[k] = totals.get(k, 0.0) + value
    out["model_pct"] = 100 * totals["low_ms_model"] / totals["elapsed_ms"]
    out["min_pct"] = 100 * totals["low_ms_min"] / totals["elapsed_ms"]
    out["max_pct"] = 100 * totals["low_ms_max"] / totals["elapsed_ms"]
    out["ratios"] = {str(b): totals[f"scaled_ms_b{b}"] / totals["elapsed_ms"] for b in (2, 4, 8)}
    return out


def predict(profile, row, batch):
    """Scale the two distinct measured B=1 phases; do not fabricate benchmark rows."""
    if batch == 1:
        return 1.0, 1.0
    if batch not in (2, 4, 8):
        return None, None
    budget = row["moe_phase_ms"]
    predicted_moe = 0.0
    for phase in ("early", "steady", "cache"):
        ratio = profile["1" if phase == "early" else "4"]["ratios"][str(batch)]
        # Cache-only nonvideo work has no video operand; optimistic limit is
        # full weight reuse (or zero work if it was entirely skipped).
        predicted_moe += budget[phase] * (ratio if phase != "cache" else 1.0)
    ratio = predicted_moe / row["moe_ms"]
    rest = row["step_ms"] - row["moe_ms"]
    return ratio, batch * row["step_ms"] / (predicted_moe + batch * rest)
