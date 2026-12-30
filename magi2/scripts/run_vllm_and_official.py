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

VLLM_OMNI_CONFIGS = [
    # 2B: 4x GB200 Tuned Striped DLO r=20
    {
        "name": "om_4g_bf16_u4_r20",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 20,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": True,
        "text_encoder_tp_size": 4,
        "vae_patch_parallel_size": 4,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_4g_r20", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_4g_bf16_u4_r20_720p_2s", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r20_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r20_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r20_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
    # 2B-ablation: 4x GB200 Striped DLO r=12 (Residency scaling curve: r=0 vs r=12 vs r=20)
    {
        "name": "om_4g_bf16_u4_r12",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 12,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": True,
        "text_encoder_tp_size": 4,
        "vae_patch_parallel_size": 4,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_4g_r12", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_4g_bf16_u4_r12_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r12_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2C: 4x GB200 Striped DLO r=20 + SOL_ATTN
    {
        "name": "om_4g_bf16_u4_r20_sol",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 20,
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
            {"case_id": "om_4g_bf16_u4_r20_sol_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r20_sol_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2D: 4x GB200 Striped DLO r=20 + Cache-DiT
    {
        "name": "om_4g_bf16_u4_r20_cache",
        "num_gpus": 4,
        "ulysses": 4,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 20,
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
            {"case_id": "om_4g_bf16_u4_r20_cache_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_4g_bf16_u4_r20_cache_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2E: 2x GB200 Native BF16 U2 Striped DLO r=10 (674 GiB streamed < 739 GiB Grace RAM!)
    {
        "name": "om_2g_bf16_u2_r10",
        "num_gpus": 2,
        "ulysses": 2,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 10,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": True,
        "text_encoder_tp_size": 2,
        "vae_patch_parallel_size": 2,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_2g_r10", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_2g_bf16_u2_r10_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_2g_bf16_u2_r10_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
            {"case_id": "om_2g_bf16_u2_r10_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    # 2F: 1x GB200 Native BF16 U1 Striped DLO r=5
    {
        "name": "om_1g_bf16_u1_r5",
        "num_gpus": 1,
        "ulysses": 1,
        "tp": 1,
        "dlo": True,
        "dlo_resident_layers": 5,
        "dlo_retain_resident": True,
        "dlo_striped": True,
        "pin_cpu_memory": True,
        "copy_engine": False,
        "text_encoder_tp_size": 1,
        "vae_patch_parallel_size": 1,
        "sol_attn": False,
        "cache_dit": False,
        "warmups": [
            {"case_id": "wu_om_1g_r5", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "om_1g_bf16_u1_r5_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "om_1g_bf16_u1_r5_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
]

OFFICIAL_CONFIGS = [
    {
        "name": "off_4g_bf16_r20",
        "num_gpus": 4,
        "resident_layers": 20,
        "warmups": [
            {"case_id": "wu_off_4g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "off_4g_bf16_r20_720p_2s", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_4g_bf16_r20_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_4g_bf16_r20_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
            {"case_id": "off_4g_bf16_r20_720p_10s", "seconds": 10, "resolution": "720p", "fps": 25, "steps": 16},
        ],
    },
    {
        "name": "off_2g_bf16_r10",
        "num_gpus": 2,
        "resident_layers": 10,
        "warmups": [
            {"case_id": "wu_off_2g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "off_2g_bf16_r10_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_2g_bf16_r10_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
    {
        "name": "off_1g_bf16_r5",
        "num_gpus": 1,
        "resident_layers": 5,
        "warmups": [
            {"case_id": "wu_off_1g", "seconds": 2, "resolution": "720p", "fps": 25, "steps": 2},
        ],
        "workloads": [
            {"case_id": "off_1g_bf16_r5_720p_5s", "seconds": 5, "resolution": "720p", "fps": 25, "steps": 16},
            {"case_id": "off_1g_bf16_r5_540p_10s", "seconds": 10, "resolution": "540p", "fps": 12.5, "steps": 16},
        ],
    },
]


def all_done(workloads):
    for w in workloads:
        p = RESULTS / f"{w['case_id']}.json"
        if not p.exists():
            return False
        try:
            if json.loads(p.read_text()).get("status") != "ok":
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
        print(f"[SUITE2] Lingering GPU procs: {out}", flush=True)
        time.sleep(5)


def run_cmd(cmd, env, log_path, tag):
    print(f"\n========== [SUITE2] START {tag} ==========", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w") as f:
        p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    dt = round(time.perf_counter() - t0, 1)
    print(f"========== [SUITE2] END {tag} rc={p.returncode} ({dt}s) ==========", flush=True)
    wait_gpu_clear()


def main():
    phases = set(sys.argv[1:]) if len(sys.argv) > 1 else {"vllm_omni", "official"}

    if "vllm_omni" in phases:
        for cfg in VLLM_OMNI_CONFIGS:
            if all_done(cfg["workloads"]):
                print(f"[SUITE2] SKIP {cfg['name']}", flush=True)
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
                print(f"[SUITE2] SKIP {cfg['name']}", flush=True)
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

    print("\n========== [SUITE2] ALL PHASES COMPLETED ==========", flush=True)


if __name__ == "__main__":
    main()
