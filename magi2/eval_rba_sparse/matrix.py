"""Freeze B1 inputs from A1. No engine, network or GPU dependency."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAGI = HERE.parent
RBA = "8745c3ca7bc9d9e8e7beca6e0e802b53a0c9f77e"
SCENES = {
    "P02": "FPV 穿窗追骑",
    "P03": "逆变焦",
    "P04": "三人交叉遮挡",
    "P05": "碎片、水和烛火",
    "P07": "霓虹与票根",
    "P08": "手部与钢琴",
    "P09": "英语双人抢答",
    "P10": "普通话双人对白",
    "WOK": "雨夜夜市",
}
# Full paired panel includes both fast speech and a stretched Mandarin exchange.
PANEL = [(s, 5) for s in SCENES if s != "WOK"] + [
    (s, 10) for s in ("P02", "P05", "P10", "WOK")
]
SKIP = [5, 6, 8, 9, 10, 12, 13, 14]


def rba(cache, sparse="off", balance="v5", port="sm100"):
    options = {
        "kernel_backend": "b300",
        "b300_preset": "stack9",
        "b300_step_cache": cache,
        "sparse_mode": sparse,
        "b300_fa4_rebalance": balance,
    }
    return {
        "engine": "rba",
        "n": 8,
        "precision": "bf16",
        "port": port,
        "options": options,
    }


def omni(mode, sol=False):
    q = {"bf16": None, "nvfp4": {"moe": "nvfp4_per_token"}, "mxfp8": {"moe": "mxfp8"}}
    return {
        "engine": "omni",
        "n": 8,
        "precision": mode,
        "quantization": q[mode],
        "moe_backend": "flashinfer_cutedsl",
        "sol": sol,
    }


def sglang(n=8, mixed=False, sol=False, keep=40, s5=False):
    return {
        "engine": "sglang",
        "n": n,
        "precision": "nvfp4_cost" if mixed else "bf16",
        "resident": keep,
        "sol": sol,
        "scm": "magi2_s5" if s5 else None,
    }


HOPPER = {
    "engine": "rba",
    "n": 4,
    "precision": "fp8",
    "port": "hopper",
    "options": {
        "kernel_backend": "hopper",
        "hopper_tier": "fp8_4g",
        "sparse_mode": "off",
    },
}
PROFILES = {
    "Stock": rba("agy_hybrid", "auto", port="upstream"),
    "StockD": rba("dense", balance="off", port="upstream"),
    "StockV": rba("dense", port="upstream"),
    "StockP": rba("agy_hybrid", "protect", port="upstream"),
    "D": rba("dense", balance="off"),
    "V": rba("dense"),
    "L": rba("s8_legacy", balance="off"),
    "H": rba("agy_hybrid"),
    "P": rba("agy_hybrid", "protect"),
    "P15": rba("agy_hybrid", "protect", port="sm100-wide"),
    "LX": {**rba("s8_legacy", balance="off"), "stage_experts": 18},
    "HX": {**rba("agy_hybrid", balance="off"), "stage_experts": 18},
    "R4G": HOPPER,
    "R4B": HOPPER,
    "O": omni("bf16"),
    "OX": omni("mxfp8"),
    "ON": omni("nvfp4"),
    "OS": omni("bf16", sol=True),
    "ONS": omni("nvfp4", sol=True),
    "S": sglang(),
    "SO": sglang(keep=32),
    "SF": sglang(sol=True, s5=True),
    "SU": {**sglang(sol=True), "scm": "magi2_s7", "dense_steps": 0},
    "S4G": sglang(4, mixed=True, sol=True, s5=True),
    "S4B": sglang(4, mixed=True, sol=True, s5=True),
}


def inputs():
    src = MAGI / "eval_complex_h3/prompts"
    ref = {
        (p["scene"], p["seconds"]): p["magi"]
        for p in json.loads((src / "manifest.json").read_text())
    }
    prompts = {}
    for scene, seconds in PANEL + [("P02", 15), ("P09", 10)]:
        if scene == "WOK":
            file = MAGI / "scripts/vivid_prompt.txt"
        else:
            file = src / ref[scene, seconds]["file"]
        text = file.read_text().strip()
        sha = hashlib.sha256(text.encode()).hexdigest()
        if scene != "WOK":
            assert sha == ref[scene, seconds]["prompt_sha256"]
        prompts[f"{scene}_{seconds}"] = {
            "file": str(file.relative_to(MAGI)),
            "sha256": sha,
            "prompt": text,
        }
    return prompts


def matrix():
    prompts = inputs()
    jobs = []

    def repeat(first, *, reprime=False):
        # When the original process already exited, explicitly pay for another
        # full shape-prime in the new process. Never call a cold restart "hot".
        job_id = first["id"]
        if reprime:
            first = {
                **first,
                "id": job_id + "_prime",
                "prime_of": job_id,
                "panel": False,
            }
            jobs.append(first)
        jobs.append(
            {
                **first,
                "id": job_id + "_repeat",
                "repeat_of": first["id"],
                "panel": False,
            }
        )
        jobs[-1].pop("prime_of", None)

    for name, profile in PROFILES.items():
        if name.startswith("Stock"):
            work = (
                [("P02", 4), ("P02", 5), ("P02", 10)]
                if name == "Stock"
                else [("P02", 5)]
            )
        elif name == "P15":
            work = [("P02", 15)]
        elif name in ("HX", "LX"):
            work = [("P02", t) for t in (5, 10, 15)]
        else:
            work = [("P02", t) for t in (5, 10)]
            if profile["engine"] == "rba":
                work = [("P02", 2)] + work + [("preview", 10)]
            if name in ("D", "H", "P", "O", "ON", "S", "SF", "SU", "S4B", "S4G"):
                work += [x for x in PANEL if x not in work]
            work.append(("P02", 15))
            if name in ("D", "V"):
                # The original 10 s measurements kept final hashes only. Audit
                # a new 10 s prompt without changing those latency samples.
                work.append(("P09", 10))
        for scene, sec in work:
            if sec == 15 and name in ("D", "V", "H", "P"):
                for t in (5, 10):
                    first = next(
                        row for row in jobs if row["id"] == f"{name}_P02_{t}s_720"
                    )
                    repeat(first)
                for suffix in ("2s_720", "10s_540"):
                    first = next(
                        row for row in jobs if row["id"] == f"{name}_P02_{suffix}"
                    )
                    repeat(first, reprime=True)
            size = 540 if scene == "preview" else 720
            if size == 540:
                scene = "P02"
            key = f"{scene}_{max(5, sec)}"
            jobs.append(
                {
                    "id": f"{name}_{scene}_{sec}s_{size}",
                    "group": name,
                    "scene": scene,
                    "seconds": sec,
                    "size": size,
                    "fps": 25 if size == 720 else 12.5,
                    "seed": 42,
                    "steps": 16,
                    "input": key,
                    "prompt_sha256": prompts[key]["sha256"],
                    "panel": (scene, sec) in PANEL and size == 720,
                }
            )
            if scene == "P09" and sec == 10:
                jobs[-1]["velocity_audit"] = True
            if sec == 15 and name in ("D", "V", "H", "P15"):
                repeat(jobs[-1], reprime=name in ("D", "V"))
            if (
                scene == "P02"
                and sec in (5, 10, 15)
                and size == 720
                and (name == "R4B" or profile["engine"] != "rba" and name != "S4G")
            ):
                repeat(jobs[-1])
    assert len({r["id"] for r in jobs}) == len(jobs)
    lock = json.loads((MAGI / "results/ckpt_manifest.json").read_text())
    versions = json.loads((MAGI / "revisions.json").read_text())["setup_envs_cmp"]
    return {
        "engines": {"RBA-MAGI-2": RBA, **versions},
        "checkpoints": {
            v["repo_id"]: v["revision"] for v in lock.values() if isinstance(v, dict)
        },
        "nvfp4_check_only": {
            "DAGroup-PKU/RBA-MAGI-2-NVFP4": "2ddb95ef6891ed1111d9c380ef029e3efc6da2dd"
        },
        "scenes": SCENES,
        "panel": PANEL,
        "prompts": prompts,
        "profiles": PROFILES,
        "sglang_scm_skip": {
            "magi2_s5": [8, 10, 11, 13, 14],
            "magi2_s7": [5, 7, 9, 10, 11, 13, 14],
        },
        "long_context": {
            "groups": ["H", "P15"],
            "ep_tile_rows": 32768,
            "applies_when": "s * heads * top_k * dim >= 2**31",
            "original_probe_rows": 65536,
        },
        "jobs": jobs,
        "skip": SKIP,
        "hybrid": {
            "front": 0,
            "back": 0,
            "video_coeff": 0.8,
            "max_ratio": 2,
            "feedback": 0.7,
        },
        "legacy": {"front": 2, "back": 2, "order": 1, "gain": 0.65, "feedback": 0.7},
        "protect": {
            "steps": [3, 4, 7, 11, 15],
            "layers": ["6:23"] * 4 + ["2:38"],
            "visits": 104,
            "block": [256, 128],
            "mean_budget": 0.24,
            "original_valid_max": 262144,
        },
    }


if __name__ == "__main__":
    data = matrix()
    (HERE / "matrix.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    print(len(data["jobs"]), "candidate jobs;", len(PANEL), "paired inputs")
