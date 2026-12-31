"""Keep hardware kernel durations distinct from the exclusive critical-path clock."""

import gzip
import json
from collections import Counter

import numpy as np

from check_env import HERE
from roofline import describe
from run import load


def group(name):
    key = name.lower()
    if "moe_w4a16_kernel" in key:
        return "W4A16"
    if "blockscaled_contiguous_gather_grouped_gemm" in key:
        return "W4A4 FC1"
    if "blockscaled_contiguous_grouped_gemm_finalize" in key:
        return "W4A4 FC2"
    if "2cta_fp8_kernel" in key or "_grouped_fp8_expert_mm" in key:
        return "FP8"
    if "flashattentionforward" in key or "flash_fwd" in key:
        return "FA4"
    if "sol_attn" in key or "solattn" in key:
        return "Sol"
    if "nccldevkernel" in key or "ncclkernel" in key:
        return "NCCL"
    if "ipc_a2a" in key or "memcpy ptop" in key:
        return "IPC/peer copy"
    if "mhc_" in key:
        return "mHC"
    if "_route_tokens" in key:
        return "router"
    return "other"


def trace_summary(folder):
    path = folder / "kernels.json.gz"
    if not path.exists():
        raise ValueError(f"Missing GPU timeline for {folder.name}")
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    counts, us = Counter(), Counter()
    for ix, device, stream, start, duration in data["kernels"]:
        name = data["names"][ix]
        if name in ("allToAllSingleImpl", "all_gather_into_tensor", "allGatherImpl"):
            continue  # nested collective annotations, not independent kernels
        key = group(name)
        counts[key] += 1
        us[key] += duration
    assert sum(counts[f] for f in ("W4A4 FC1", "FP8")) > 0
    return {
        "id": folder.name,
        "rank": 0,
        "step": data["step"],
        "events": len(data["kernels"]),
        "calls": dict(counts),
        "kernel_ms": {k: v / 1000 for k, v in us.items()},
        "routed_gemm_ms": sum(us[k] for k in ("W4A16", "W4A4 FC1", "W4A4 FC2", "FP8")) / 1000,
        "trace": str(path.relative_to(HERE)),
    }


def layer_rows(folder):
    for step in (1, 4):
        for rank in range(4):
            with np.load(folder / f"counts-{step}-r{rank}.npz") as sample:
                assert sample["video"].shape == (36, 4, 256)
                totals = sample["video"] + sample["nonvideo"]
                ms = load(folder / f"rank{rank}.json")["steps"][step]["routed_layer_ms"]
                fmt = "fp8" if "_fp8_" in folder.name else "w4a16" if step == 1 else "w4a4"
                for i, x in enumerate(totals):
                    yield {
                        "profile": folder.name,
                        "rank": rank,
                        "step": step,
                        "layer": i + 2,
                        "routed_ms": ms[i],
                        **describe(x, fmt),
                    }


def replay_summary(folder):
    groups = []
    for step in (1, 4):
        sums = Counter()
        for rank in range(4):
            parts = load(folder / f"replay-{step}-r{rank}.json")
            for entry in parts:
                for side in ("low", "high", "joint"):
                    sums[side] += entry[side]
        isolated = sums["low"] + sums["high"]
        groups.append(
            {
                "id": folder.name,
                "step": step,
                "low_ms_per_gpu": sums["low"] / 4,
                "high_ms_per_gpu": sums["high"] / 4,
                "joint_ms_per_gpu": sums["joint"] / 4,
                "split_low_pct": 100 * sums["low"] / isolated,
                "split_penalty_pct": 100 * (isolated / sums["joint"] - 1),
            }
        )
    return groups
