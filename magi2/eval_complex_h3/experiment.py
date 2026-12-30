"""Predeclared workloads, portable engine arguments, and prompt identity checks."""

import json
from pathlib import Path

from prompts.suite import DEEP, EDGE, SCALE, SEED, digest, render

ROOT = Path(__file__).resolve().parent
CASES = {
    (p["scene"], p["seconds"]): p
    for p in json.loads((ROOT / "prompts/manifest.json").read_text(encoding="utf-8"))
}
MAIN = ("M", "MD3", "MW", "H4", "HS")
# SGLang interprets this request field as quality on a 0–100 scale, not as
# an x264 CRF. See runtime/postprocess/video/encoder.py of the pinned revision.
SG_QUALITY = 64
assert int((1 - SG_QUALITY / 100) * 51) == 18
H_CACHE = {
    "Fn_compute_blocks": 1,
    "Bn_compute_blocks": 0,
    "max_warmup_steps": 4,
    "residual_diff_threshold": 0.12,
    "max_continuous_cached_steps": 2,
}
PROFILES = {
    "M": ("MAGI-2 · BF16 R20", 4, "bf16", "fa", None),
    "MF": ("MAGI-2 · FP8", 4, "fp8_experts_fast", "fa", None),
    "MW": ("MAGI-2 · W4A4 S5", 4, "nvfp4_w4a4", "fa", 5),
    "MN": ("MAGI-2 · Mixed", 4, "nvfp4_cost", "fa", None),
    "MS": ("MAGI-2 · Mixed S5", 4, "nvfp4_cost", "fa", 5),
    "H1": ("H3 · BF16 U1", 1, "bf16", "fa", None),
    "H2": ("H3 · BF16 U2", 2, "bf16", "fa", None),
    "H4": ("H3 · BF16 U4", 4, "bf16", "fa", None),
    "HS": ("H3 · SubBlock + Cache-DiT", 4, "bf16", "subblock_sparse_attn", H_CACHE),
    "HF": ("H3 · MXFP8", 4, "mxfp8", "fa", None),
}
for d, s in [(2, 5), (3, 5), (4, 5), (3, 4), (3, 6)]:
    key = f"MD{d}" + (f"S{s}" if s != 5 else "")
    PROFILES[key] = (f"MAGI-2 · Mixed D{d} S{s}", 4, "nvfp4_cost", "sol_attn", s)


def server(group):
    """Same launch for the per-request SCM sweep."""
    return {"MD3S4": "MD3", "MD3S6": "MD3", "MS": "MN"}.get(group, group)


def profile(group):
    label, n, precision, attn, cache = PROFILES[group]
    h = group.startswith("H")
    config = {
        "label": label,
        "gpus": n,
        "tp": 1,
        "sp": n,
        "ulysses": n,
        "ring": 1,
        "dp": 1,
        "ep": None if h else 4,
        "batch": 1,
        "concurrency": 1,
        "precision": precision,
        "attention": attn,
        "steps": 49 if h else 16,
        "engine": "vllm-omni" if group == "M" else "sglang",
        "weights": "MiniMaxAI/MiniMax-H3" if h else "sand-ai/MAGI-2",
        "cache_dit": cache if h or not cache else {"scm_preset": f"magi2_s{cache}"},
    }
    if attn == "sol_attn":
        config["attention_config"] = {"tau": 1.0, "dense_steps": int(group[2]), "kv_splits": "auto"}
    if group == "HS":
        config["attention_config"] = {"sparsity": 0.75, "skip_first_steps": 10}
    if group == "M":
        config["pipeline"] = {
            "model_class_name": "Magi2VideoPipeline",
            "enable_distributed_layerwise_offload": True,
            "dlo_use_allgather": False,
            "dlo_resident_layers": 20,
            "pin_cpu_memory": True,
            "enforce_eager": True,
            "custom_pipeline_args": {"magi2_dlo_retain_resident": True, "magi2_dlo_striped": True},
        }
        config["parallel"] = {
            "tensor_parallel_size": 1,
            "sequence_parallel_size": 4,
            "ulysses_degree": 4,
            "text_encoder_tp_size": 4,
            "vae_patch_parallel_size": 4,
            "ulysses_a2a_backend": "copy_engine",
        }
    return config


def job(group, scene, seconds, size=720):
    p = CASES[scene, seconds]
    model = "h3" if group.startswith("H") else "magi"
    return {
        "id": f"{group}_{scene}_{seconds}s_{size}",
        "group": group,
        "scene": scene,
        "seconds": seconds,
        "requested_short_edge": size,
        "seed": SEED,
        "model": model,
        "prompt_sha256": p[model]["prompt_sha256"],
        "image": p["first_frame"],
        "image_sha256": p.get("image_sha256"),
    }


def inputs(j):
    entry = CASES[j["scene"], j["seconds"]]
    text = (ROOT / "prompts" / entry[j["model"]]["file"]).read_text(encoding="utf-8").strip()
    assert digest(text.encode()) == j["prompt_sha256"]
    assert text == render(int(j["scene"][1:]), j["seconds"])[j["model"]]
    if j["image"]:
        assert digest((ROOT / j["image"]).read_bytes()) == j["image_sha256"]
    return text


def plan():
    rows = {}

    def add(g, scene, sec, tag, size=720):
        j = job(g, scene, sec, size)
        row = rows.setdefault(j["id"], dict(**j, purposes=[]))
        row["purposes"].append(tag)

    for g in ["H4", "HS", "M", "MD3", "MW", "MF", "HF", "H1", "H2", "MD2", "MD4", "MN"]:
        if g in ["M", "MF", "MD3", "H1", "H2", "H4", "HS", "HF"]:
            for sec in (5, 10, 15):
                add(g, SCALE, sec, "scaling")
        if g == "MD3":
            add(g, SCALE, 10, "preview", 540)
        if g in MAIN:
            for i in range(1, 13):
                add(g, f"P{i:02}", 5, "panel")
            for scene in DEEP:
                add(g, scene, 10, "deep")
        if g in ("M", "MW", "MD3", "MF"):
            for scene in EDGE:
                add(g, scene, 15, "long")
        if g == "MF":
            for scene in DEEP:
                add(g, scene, 10, "precision")
        if g in ("MD2", "MD4", "MD3", "MN"):
            for variant in {"MD3": ("MD3S4", "MD3S6"), "MN": ("MN", "MS")}.get(g, (g,)):
                for scene in EDGE:
                    add(variant, scene, 10, "one-factor")
        if g in ("H4", "HS"):
            for sec in (5, 10, 15):
                add(g, SCALE, sec, "historical-geometry", 768)
    return list(rows.values())


def payload(j):
    c = profile(j["group"])
    sec, size = j["seconds"], j["requested_short_edge"]
    data = {
        "prompt": inputs(j),
        "seed": SEED,
        "num_inference_steps": c["steps"],
        "enable_cache_dit": bool(c["cache_dit"]),
        "output_compression": SG_QUALITY,
    }
    if c["cache_dit"]:
        data["cache_dit_params"] = c["cache_dit"]
    if j["model"] == "h3":
        data.update(
            task="fl2va" if j["image"] else "t2va",
            seconds=sec,
            target={
                "short_edge": size,
                "aspect_ratio": "auto" if j["image"] else "16:9",
                "duration_seconds": sec,
            },
            flow_shift=12.0,
            audio_flow_shift=3.0,
        )
        if j["image"]:
            data["conditions"] = [
                {"type": "image", "role": "keyframe", "frame_index": 0, "uri": (ROOT / j["image"]).as_uri()}
            ]
    else:
        data.update(
            target={
                "resolution": f"{size}p",
                "aspect_ratio": "16:9",
                "fps": 25 if size == 720 else 12.5,
                "duration_seconds": sec,
            },
            quality="high",
            guidance_scale=1,
        )
        if j["image"]:
            data["input_reference"] = str(ROOT / j["image"])
    return data


def launch(g):
    c = profile(g)
    n = str(c["gpus"])
    env = {
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(int(n)))),
        "NCCL_ALGO": "^NVLS",
        "NCCL_NVLS_ENABLE": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
        "TRITON_CACHE_DIR": "$LOCAL/tmp/triton",
        "FLASHINFER_WORKSPACE_BASE": "$LOCAL/tmp/flashinfer",
    }
    if g == "M":
        env.update(
            PYTHONPATH="$LOCAL/sol_attn_lse:$LOCAL/repos/vllm-omni", VLLM_WORKER_MULTIPROC_METHOD="spawn"
        )
        return env, [
            "$OM/bin/python",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            "omni.py",
        ]
    env.update(PYTHONPATH="$LOCAL/sol_attn_lse:$LOCAL/repos/sglang/python")
    h = g.startswith("H")
    args = [
        "$SG/bin/python",
        "-m",
        "sglang.multimodal_gen.runtime.entrypoints.cli.main",
        "serve",
        "--model-path",
        "$H3" if h else "$LOCAL/ckpt",
        "--num-gpus",
        n,
        "--ulysses-degree",
        n,
        "--tp-size",
        "1",
        "--attention-backend",
        c["attention"],
        "--use-fsdp-inference",
        "false",
        "--warmup-mode",
        "off",
        "--disable-conditioning-cache",
        "--host",
        "127.0.0.1",
        "--port",
        "32172",
        "--allowed-local-media-paths",
        "$RUN/prompts",
        "--pin-cpu-memory",
        "false",
        "--component-residency",
    ]
    if h:
        args += ["all=resident", "--model-variant", "fl2va", "--minimax-h3-adaln-online", "true"]
        if g == "HF":
            args += ["--quantization", "mxfp8"]
    else:
        env.update(SGLANG_MAGI2_BASE_TIER=c["precision"], SGLANG_MAGI2_SM103_EP_OVERLAP="1")
        args += ["all=component-offload", "text_encoder=layerwise-offload", "dit=resident"]
    if "attention_config" in c:
        args += ["--attention-backend-config", json.dumps(c["attention_config"])]
    return env, args


if __name__ == "__main__":
    rows = plan()
    for j in rows:
        inputs(j)
    config = {
        "profiles": {g: profile(g) for g in PROFILES},
        "launches": {g: dict(zip(("env", "argv"), launch(g))) for g in PROFILES if g == server(g)},
        "jobs": rows,
    }
    (ROOT / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "unique jobs:",
        len(rows),
        "scaling + preview:",
        sum("scaling" in j["purposes"] or "preview" in j["purposes"] for j in rows),
    )
