"""Frozen B2 design. No torch import or device access."""

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = "70da275e613f3e8224a295db28e83d81a00c1e1b"
HISTORY = "31a20d9ac388e2608037feb0cb88667f346bb99c"
WORK = Path(os.environ.get("WORK", ".")).resolve()
OUT = Path(os.environ.get("OUT", WORK / "results")).resolve()
LIGHT = Path(os.environ.get("LIGHTX", WORK / "light")).resolve()
INPUTS = Path(os.environ.get("INPUTS", WORK / "inputs")).resolve()
BF16 = Path(os.environ.get("BF16", WORK / "ckpt")).resolve()
FP8 = Path(os.environ.get("FP8", WORK / "fp8")).resolve()
STOCK = {
    "BF": "h100/magi2_h100_8gpu_sp8_ep8_offload.json",
    "FA": "h100/magi2_h100_8gpu_sp8_ep8_fp8_offload.json",
    "DS": "h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json",
    "SP": "h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_sparse.json",
    "PG": "h100/magi2_h100_8gpu_sp8_ep8_fp8_sage_attn2_triton.json",
    "RB": "5090/magi2_5090_8gpu_sp8_ep8_bf16.json",
    "RF": "5090/magi2_5090_8gpu_sp8_ep8_fp8.json",
    "NV": "5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json",
    "RES": "magi2_8gpu_sp8_ep8.json",
}
LABELS = {
    "B": "BF16 FA4",
    "F": "FP8 FA4",
    "T": "FP8 Dense Sage2",
    "W": "FP8 Dense Sage2 + Wave",
    "Z": "FP8 Sparse Sage2 0%",
    "S80": "FP8 Sparse Sage2 80%",
    "S90": "FP8 Sparse Sage2 90%",
    "S95": "FP8 Sparse Sage2 95%",
    "G": "Progressive 16+4",
}
PANEL = ("B", "T", "S80", "S90", "S95", "G")
DEEP = ("P02", "P05", "P10", "P11", "WOK")
CASES = [(f"P{i:02}", 5) for i in range(1, 13)] + [(s, 10) for s in DEEP]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def prompt(scene, sec):
    if scene == "WOK":
        path = INPUTS / "vivid_prompt.txt"
        if not path.is_file():
            path = HERE.parent / "scripts/vivid_prompt.txt"
        text = path.read_text().strip()
    else:
        # Extra-long capacity tests reuse the longest unmodified P02 caption.
        item = next(
            x
            for x in json.loads((INPUTS / "manifest.json").read_text())
            if (x["scene"], x["seconds"]) == (scene, min(sec, 15))
        )
        text = (INPUTS / item["magi"]["file"]).read_text().strip()
        assert (
            hashlib.sha256(text.encode()).hexdigest() == item["magi"]["prompt_sha256"]
        )
    return text


def profile(group, n, resident=40):
    """Derived from pinned H100 presets. No cache, identical mux and paging policy."""
    assert group in LABELS and n in (4, 8) and (group != "W" or n == 8)
    sparse = group in ("Z", "S80", "S90", "S95")
    source = {"B": "BF", "F": "FA"}.get(group, "SP" if sparse else "DS")
    cfg = json.loads((LIGHT / "configs/magi2" / STOCK[source]).read_text())
    cfg["parallel"].update(seq_p_size=n, ep_size=n)
    cfg.update(
        sage2_load_balance=group == "W",
        use_compile=False,
        warmup=False,
        cpu_offload=resident < 40,
        text_encoder_cpu_offload=True,
        vae_cpu_offload=True,
        magi2_measure_dit=True,
        magi2_text_cache_size=0,
        token_chunk_size=32768,
        video_codec_options={"crf": "18", "preset": "fast", "thread_type": "frame"},
    )
    if resident < 40:
        cfg["offload_resident_blocks"] = resident
    else:
        cfg.pop("offload_resident_blocks", None)
    if sparse:
        cfg["sage2_sparsity"] = 0 if group == "Z" else int(group[1:]) / 100
    cfg["request_defaults"]["progressive_resolution"] = group == "G"
    return cfg


def jobs(group, n, extra=False):
    """Each hot record requires a full-length preceding generation in the same session."""
    pairs = [(5, 720), (10, 720), (15, 720)]
    if group != "G":
        pairs.insert(0, (10, 540))
    if extra:
        pairs = [(20, 720), (30, 720)]

    def item(scene, sec, target, role):
        key = f"{group}{n}_{scene}_{sec}s_{target}"
        return {
            "id": key + ("_repeat" if role == "repeat" else ""),
            "group": group,
            "n": n,
            "scene": scene,
            "sec": sec,
            "target": target,
            "role": role,
            "task": "i2av" if scene in ("P11", "P12") else "t2av",
            "fps": 25.0 if target == 720 else 12.5,
            "seed": 42,
            "steps": 16,
            "progressive": group == "G",
            "reference": key if role == "repeat" else None,
        }

    for sec, target in pairs:
        yield item("P02", sec, target, "first")
        yield item("P02", sec, target, "repeat")
    if not extra and n == 8 and group in PANEL:
        for scene, sec in CASES:
            if scene != "P02":
                yield item(scene, sec, 720, "panel")
