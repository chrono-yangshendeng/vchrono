"""Separate B1 observations from existing A1 and first-round footage."""

import csv
import json
from functools import cache
from pathlib import Path

from measure import CONFIG, HERE, RAW, sha

MAGI = HERE.parent
A1 = MAGI / "eval_complex_h3"
BASE = "85f41a53032bf245b6090714033a42101d219b9b"
SOURCE = f"https://github.com/chrono-yangshendeng/vchrono/blob/{BASE}/"
LABEL = {
    "Stock": "Stock auto · streamed TE",
    "StockD": "Stock Dense · off",
    "StockV": "Stock Dense · v5 requested",
    "StockP": "Stock Protect",
    "D": "RBA Dense",
    "V": "RBA Dense + v5",
    "H": "RBA Hybrid S8",
    "L": "RBA Legacy F2B2",
    "P": "RBA Protect104",
    "P15": "RBA Protect104 · wide",
    "HX": "Hybrid · stage 18",
    "LX": "Legacy · stage 18",
    "R4B": "RBA FP8 · B200",
    "R4B_repeat": "RBA FP8 · B200 repeat",
    "R4G": "RBA FP8 · GB200",
    "O": "Omni FI BF16",
    "OX": "Omni FI MXFP8",
    "ON": "Omni FI NVFP4",
    "OS": "Omni FI BF16 + Sol",
    "ONS": "Omni FI NVFP4 + Sol",
    "S": "SGLang BF16",
    "SO": "SGLang BF16 R32",
    "SF": "SGLang BF16 D3 S5",
    "SU": "SGLang BF16 D0 S7",
    "S4B": "SGLang Mixed D3 S5",
    "S4G": "SGLang Mixed D3 S5 · GB200",
    "A1MD3": "A1 · Mixed D3 S5",
    "A1M": "A1 · Omni BF16 R20",
    "A1MF": "A1 · SGLang FP8",
    "A1H4": "A1 · H3 BF16",
    "A1HS": "A1 · H3 SubBlock + Cache",
}


def load(path):
    return json.loads(path.read_text())


@cache
def history_index():
    with (A1 / "measurements.csv").open(encoding="utf-8-sig") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def key(group, scene, sec):
    base, _, suffix = group.partition("_")
    return f"{base}_{scene}_{sec}s_720" + (f"_{suffix}" if suffix else "")


def panel_keys(groups):
    return [key(g, s, sec) for s, sec in CONFIG["panel"] for g in groups]


def clip_path(k):
    if not k.startswith("A1"):
        return HERE / "native" / (k + ".mp4")
    if "_WOK_" not in k:
        return A1 / "native" / (k[2:] + ".mp4")
    prefix = {
        "A1M": "01_lossless_bf16_vllm_r20",
        "A1MD3": "06_nvfp4_mixed_sol_s5_sglang",
    }
    return MAGI / "compare_videos" / (prefix[k.split("_")[0]] + ".mp4")


def entry(k):
    if not k.startswith("A1"):
        return load(RAW / (k + ".json"))
    group, scene, dur, size = k.split("_")
    sec = int(dur[:-1])
    p = clip_path(k)
    prompt_sha = CONFIG["prompts"][f"{scene}_{sec}"]["sha256"]
    if scene == "WOK":
        r = load(p.with_suffix(".json"))
        source = "GB200 · night market"
        streams = {
            "sha256": sha(p.read_bytes()),
            "video": {"nb_read_frames": "250", "avg_frame_rate": "25/1"},
        }
    else:
        r = load(A1 / "raw" / (k[2:] + ".json"))
        source = "A1 · GB200"
        streams = r["streams"]
        assert (
            r["prompt_sha256"] == prompt_sha
            and r["seed"] == 42
            and r["config"]["steps"] == 16
        )
        assert streams["sha256"] == history_index()[k[2:]]["file_sha256"]
    return {
        "id": k,
        "group": group,
        "scene": scene,
        "size": int(size),
        "seconds": sec,
        "seed": 42,
        "fps": 25,
        "steps": 16,
        "panel": True,
        "source": source,
        "streams": streams,
        "e2e_s": r["e2e_s"],
        "prompt_sha256": prompt_sha,
    }


def verified(k):
    path, row = clip_path(k), entry(k)
    assert sha(path.read_bytes()) == row["streams"]["sha256"], k
    return path, row


def native_records():
    planned = {j["id"]: j for j in CONFIG["jobs"]}
    for path in sorted(RAW.glob("*.json")):
        if path.stem not in planned:
            continue
        row = load(path)
        assert all(row[field] == v for field, v in planned[path.stem].items()), path
        assert row["nvml"]["samples"] > 0
        yield row


def link(path: Path):
    return SOURCE + path.relative_to(MAGI.parent).as_posix()
