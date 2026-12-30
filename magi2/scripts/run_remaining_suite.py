import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("VCHRONO_MAGI2_DIR", str(Path(__file__).resolve().parent.parent)))
SCRIPTS = Path(__file__).resolve().parent
CONFIGS = BASE / "configs"
RESULTS = BASE / "results"
LOGS = BASE / "logs"

CONFIGS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Phase 1: SGLang Diffusion high-value 4x GB200 configs (only ~79 GiB Host RSS!)
# ---------------------------------------------------------------------------
SGLANG_CONFIGS = [
    # 1A-part2: Complete the 7 remaining cases from sg_4g_fp8_u4 (Cache-DiT S4/S5/S6 & 540p)
    {
        "name": "sg_4g_fp8_u4_part2",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "precision": "fp8_experts_fast",
        "attention_backend": "fa",
        "resident_layers": 40,
        "port": 30000,
        "env": {
            "SGLANG_MAGI2_BASE_TIER": "fp8_experts_fast",
            "SGLANG_MAGI2_SM103_EP_OVERLAP": "1",
        },
        "extra_args": [
            "--component-residency",
            "all=component-offload",
            "text_encoder=layerwise-offload",
            "dit=resident",
        ],
        "warmups": [
            {"seconds": 2, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": False},
        ],
        "workloads": [
            {"case_id": "sg_4g_fp8_u4_720p_5s_s5", "seconds": 5, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
            {"case_id": "sg_4g_fp8_u4_720p_10s_s4", "seconds": 10, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s4"},
            {"case_id": "sg_4g_fp8_u4_720p_10s_s5", "seconds": 10, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
            {"case_id": "sg_4g_fp8_u4_720p_10s_s6", "seconds": 10, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s6"},
            {"case_id": "sg_4g_fp8_u4_540p_5s_dense", "seconds": 5, "resolution": "540p", "fps": 12.5, "quality": "high", "enable_cache_dit": False},
            {"case_id": "sg_4g_fp8_u4_540p_10s_dense", "seconds": 10, "resolution": "540p", "fps": 12.5, "quality": "high", "enable_cache_dit": False},
            {"case_id": "sg_4g_fp8_u4_540p_10s_s5", "seconds": 10, "resolution": "540p", "fps": 12.5, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
        ],
    },
    # 1B-kvcpu: Test whether SGLANG_MAGI2_ASYM_KV_OFFLOAD=always rescues FP8+Sol+S5 at 10s on 185 GiB GB200
    {
        "name": "sg_4g_fp8_sol_kvcpu",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "precision": "fp8_experts_fast",
        "attention_backend": "sol_attn",
        "attention_backend_config": {"tau": 1.0, "dense_steps": 3, "kv_splits": "auto"},
        "resident_layers": 40,
        "port": 30001,
        "env": {
            "SGLANG_MAGI2_BASE_TIER": "fp8_experts_fast",
            "SGLANG_MAGI2_SM103_EP_OVERLAP": "1",
            "SGLANG_MAGI2_ASYM_KV_OFFLOAD": "always",
        },
        "extra_args": [
            "--component-residency",
            "all=component-offload",
            "text_encoder=layerwise-offload",
            "dit=resident",
        ],
        "warmups": [
            {"seconds": 5, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
        ],
        "workloads": [
            {"case_id": "sg_4g_fp8_sol_kvcpu_720p_10s_s5", "seconds": 10, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
        ],
    },
    # 1C-sol: Flagship GB200 185 GiB candidate — NVFP4 Mixed (nvfp4_cost) + Sol-Attn D3 + Cache-DiT S5!
    {
        "name": "sg_4g_nvfp4_cost_sol",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "precision": "nvfp4_cost",
        "attention_backend": "sol_attn",
        "attention_backend_config": {"tau": 1.0, "dense_steps": 3, "kv_splits": "auto"},
        "resident_layers": 40,
        "port": 30002,
        "env": {
            "SGLANG_MAGI2_BASE_TIER": "nvfp4_cost",
            "SGLANG_MAGI2_SM103_EP_OVERLAP": "1",
        },
        "extra_args": [
            "--component-residency",
            "all=component-offload",
            "text_encoder=layerwise-offload",
            "dit=resident",
        ],
        "warmups": [
            {"seconds": 5, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": False},
        ],
        "workloads": [
            {"case_id": "sg_4g_nvfp4_sol_720p_5s_dense", "seconds": 5, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": False},
            {"case_id": "sg_4g_nvfp4_sol_720p_5s_s5", "seconds": 5, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
            {"case_id": "sg_4g_nvfp4_sol_720p_10s_dense", "seconds": 10, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": False},
            {"case_id": "sg_4g_nvfp4_sol_720p_10s_s5", "seconds": 10, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
            {"case_id": "sg_4g_nvfp4_sol_720p_15s_s5", "seconds": 15, "resolution": "720p", "fps": 25, "quality": "high", "enable_cache_dit": True, "scm_preset": "magi2_s5"},
        ],
    },
]

# ---------------------------------------------------------------------------
# Phase 2: vLLM-Omni (Magi2VideoPipeline)
# ---------------------------------------------------------------------------
VLLM_OMNI_CONFIGS = [
    # 2A: 4x GB200 Native BF16 DLO r=0 (official gb200: &stream_four recipe)
    {
        "name": "om_4g_bf16_u4_r0",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 0,
        "dlo_retain_resident": False,
        "dlo_striped": False,
        "pin_cpu_memory": True,
        "copy_engine": False,
        "text_encoder_tp_size": 4,
        "vae_patch_parallel_size": 4,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_4g_r0", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_4g_bf16_u4_r0_720p_2s", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r0_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r0_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r0_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
    # 2B: 4x GB200 Native BF16 DLO r=18 + retain_resident + copy_engine
    {
        "name": "om_4g_bf16_u4_r18",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 18,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": True,
        "text_encoder_tp_size": 4,
        "vae_patch_parallel_size": 4,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_4g_r18", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_4g_bf16_u4_r18_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r18_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r18_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
    # 2C: 4x GB200 Native BF16 DLO r=18 + SOL_ATTN
    {
        "name": "om_4g_bf16_u4_r18_sol",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 18,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": True,
        "text_encoder_tp_size": 4,
        "vae_patch_parallel_size": 4,
        "sol_attn": True,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_4g_sol", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_4g_bf16_u4_r18_sol_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r18_sol_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2D: 4x GB200 Native BF16 DLO r=18 + Cache-DiT
    {
        "name": "om_4g_bf16_u4_r18_cache",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 18,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": True,
        "text_encoder_tp_size": 4,
        "vae_patch_parallel_size": 4,
        "sol_attn": False,
        "cache_dit": True,
        "warmups": [
            {"case_id": "wu_om_4g_cache", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_4g_bf16_u4_r18_cache_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r18_cache_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2E: 2x GB200 Native BF16 U2 DLO r=0
    {
        "name": "om_2g_bf16_u2_r0",
        "num_gpus": 2,
        "ulysses": 2,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 0,
        "dlo_retain_resident": False,
        "dlo_striped": False,
        "pin_cpu_memory": True,
        "copy_engine": False,
        "text_encoder_tp_size": 2,
        "vae_patch_parallel_size": 2,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_2g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_2g_bf16_u2_r0_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_2g_bf16_u2_r0_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
            {"case_id": "om_2g_bf16_u2_r0_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2F: 1x GB200 Native BF16 U1 DLO r=0
    {
        "name": "om_1g_bf16_u1_r0",
        "num_gpus": 1,
        "ulysses": 1,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 0,
        "dlo_retain_resident": False,
        "dlo_striped": False,
        "pin_cpu_memory": True,
        "copy_engine": False,
        "text_encoder_tp_size": 1,
        "vae_patch_parallel_size": 1,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_1g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_1g_bf16_u1_r0_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_1g_bf16_u1_r0_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
]

# ---------------------------------------------------------------------------
# Phase 3: Official SandAI-org/MAGI-2 (unmodified OOM + 0-pinned block offload)
# ---------------------------------------------------------------------------
OFFICIAL_CONFIGS = [
    {
        "name": "off_4g_bf16_r18",
        "num_gpus": 4,
        "resident_layers": 18,
        "warmups": [
            {"case_id": "wu_off_4g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "off_4g_bf16_r18_720p_2s", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_4g_bf16_r18_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_4g_bf16_r18_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
            {"case_id": "off_4g_bf16_r18_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    {
        "name": "off_2g_bf16_r6",
        "num_gpus": 2,
        "resident_layers": 6,
        "warmups": [
            {"case_id": "wu_off_2g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "off_2g_bf16_r6_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_2g_bf16_r6_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
    {
        "name": "off_1g_bf16_r4",
        "num_gpus": 1,
        "resident_layers": 4,
        "warmups": [
            {"case_id": "wu_off_1g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "off_1g_bf16_r4_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_1g_bf16_r4_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
]


def all_done(workloads):
    for w in workloads:
        p = RESULTS / f"{w['case_id']}.json"
        if not p.exists():
            return False
        try:
            d = json.loads(p.read_text())
            if d.get("status") != "ok":
                return False
        except Exception:
            return False
    return True


def wait_gpu_clear():
    time.sleep(3)
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if out:
        print(f"[SUITE] Warning: lingering GPU processes: {out}", flush=True)
        time.sleep(5)


def run_cmd(cmd, env, log_path, tag):
    print(f"\n========== [SUITE] START {tag} ==========", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w") as f:
        p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    dt = round(time.perf_counter() - t0, 1)
    print(f"========== [SUITE] END {tag} rc={p.returncode} ({dt}s) ==========", flush=True)
    wait_gpu_clear()


def main():
    phases = set(sys.argv[1:]) if len(sys.argv) > 1 else {"sglang", "vllm_omni", "official"}

    if "sglang" in phases:
        for cfg in SGLANG_CONFIGS:
            if all_done(cfg["workloads"]):
                print(f"[SUITE] SKIP {cfg['name']} (already done)", flush=True)
                continue
            cpath = CONFIGS / f"{cfg['name']}.json"
            cpath.write_text(json.dumps(cfg, indent=2))
            env = os.environ.copy()
            run_cmd(
                ["/tmp/vchrono/sg/bin/python", "-u", str(SCRIPTS / "bench_sglang_magi2.py"), "--config-json", str(cpath)],
                env,
                LOGS / f"run_{cfg['name']}.log",
                cfg["name"],
            )

    if "vllm_omni" in phases:
        for cfg in VLLM_OMNI_CONFIGS:
            if all_done(cfg["workloads"]):
                print(f"[SUITE] SKIP {cfg['name']} (already done)", flush=True)
                continue
            cpath = CONFIGS / f"{cfg['name']}.json"
            cpath.write_text(json.dumps(cfg, indent=2))
            n = cfg["num_gpus"]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(n))
            env["PATH"] = f"/data/vchrono_magi2/bin:/tmp/vchrono/vllm_omni/bin:{env.get('PATH', '')}"
            env["PYTHONPATH"] = "/data/vchrono_magi2/sol_attn_lse:/data/vchrono_magi2/repos/vllm-omni"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["NCCL_ALGO"] = "^NVLS"
            env["NCCL_NVLS_ENABLE"] = "0"
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            env["TRITON_CACHE_DIR"] = "/data/vchrono_magi2/tmp/triton"
            env["TOKENIZERS_PARALLELISM"] = "false"
            run_cmd(
                [
                    "/tmp/vchrono/vllm_omni/bin/torchrun",
                    "--standalone",
                    f"--nproc-per-node={n}",
                    str(SCRIPTS / "bench_vllm_omni_magi2.py"),
                    "--config-json",
                    str(cpath),
                ],
                env,
                LOGS / f"run_{cfg['name']}.log",
                cfg["name"],
            )

    if "official" in phases:
        oom_json = RESULTS / "off_4g_unmodified_oom.json"
        if not oom_json.exists():
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
            env["PATH"] = f"/data/vchrono_magi2/bin:/tmp/vchrono/magi2_off/bin:{env.get('PATH', '')}"
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["NCCL_ALGO"] = "^NVLS"
            env["NCCL_NVLS_ENABLE"] = "0"
            env["MAGI2_CKPT_ROOT"] = "/data/vchrono_magi2/ckpt"
            run_cmd(
                [
                    "/tmp/vchrono/magi2_off/bin/torchrun",
                    "--standalone",
                    "--nproc-per-node=4",
                    str(SCRIPTS / "bench_official_magi2.py"),
                    "--unmodified",
                ],
                env,
                LOGS / "run_off_4g_unmodified_oom.log",
                "off_4g_unmodified_oom",
            )

        for cfg in OFFICIAL_CONFIGS:
            if all_done(cfg["workloads"]):
                print(f"[SUITE] SKIP {cfg['name']} (already done)", flush=True)
                continue
            cpath = CONFIGS / f"{cfg['name']}.json"
            cpath.write_text(json.dumps(cfg, indent=2))
            n = cfg["num_gpus"]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(n))
            env["PATH"] = f"/data/vchrono_magi2/bin:/tmp/vchrono/magi2_off/bin:{env.get('PATH', '')}"
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["NCCL_ALGO"] = "^NVLS"
            env["NCCL_NVLS_ENABLE"] = "0"
            env["MAGI2_CKPT_ROOT"] = "/data/vchrono_magi2/ckpt"
            run_cmd(
                [
                    "/tmp/vchrono/magi2_off/bin/torchrun",
                    "--standalone",
                    f"--nproc-per-node={n}",
                    str(SCRIPTS / "bench_official_magi2.py"),
                    "--config-json",
                    str(cpath),
                ],
                env,
                LOGS / f"run_{cfg['name']}.log",
                cfg["name"],
            )

    print("\n========== [SUITE] ALL REQUESTED PHASES COMPLETED ==========", flush=True)


if __name__ == "__main__":
    main()
