"""Create a public, allow-listed environment record on the worker, without paths or IDs."""

import json
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path

from experiment import ROOT, digest
from run import LOCAL, RAW, save


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def packages(env):
    return json.loads(
        output(
            f"/tmp/vchrono/{env}/bin/python",
            "-c",
            """
import importlib.metadata as md, json, platform
versions={"python":platform.python_version()}
for name in ("torch","torchvision","transformers","flashinfer-python","flash-attn-4","cache-dit",
             "vllm","xgrammar","dill","pynvml","nvidia-ml-py","numpy","scipy","Pillow","opencv-python-headless","av"):
    try: versions[name]=md.version(name)
    except md.PackageNotFoundError: pass
print(json.dumps(versions))
""",
        )
    )


def main():
    gpu = output(
        "nvidia-smi",
        "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
        "--format=csv,noheader,nounits",
    ).splitlines()
    assert len(set(gpu)) == 1 and len(gpu) == 4
    name, sm, driver, mib, power = gpu[0].split(", ")
    machine = {
        "gpu": name,
        "count": len(gpu),
        "cc": sm,
        "driver": driver,
        "memory_mib": int(mib),
        "power_limit_w": float(power),
        "cpu_arch": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "meminfo_kib": {
            l.split(":")[0]: int(l.split()[1])
            for l in Path("/proc/meminfo").read_text().splitlines()
            if l.startswith(("MemTotal:", "SwapTotal:"))
        },
    }
    commits = {
        name: output("git", "-C", LOCAL / "repos" / name, "rev-parse", "HEAD")
        for name in ("sglang", "vllm-omni", "MAGI-2", "Sana")
    }
    magi = json.loads((LOCAL / "ckpt/manifest.json").read_text())
    h3 = Path(os.environ["VCHRONO_ROOT"]) / "models/MiniMax-H3"
    meta = h3 / ".cache/huggingface/download"
    files = sorted(meta.rglob("*.metadata"))
    revisions = Counter(f.read_text().splitlines()[0] for f in files)
    assert list(revisions) == ["42ed227ee7df40d41602854ae760620d6eb651fe"]
    parts = [h3 / f.relative_to(meta).with_suffix("") for f in files]
    assert all(f.is_file() and f.stat().st_size > 0 for f in parts)
    h_meta = {
        "repo_id": "MiniMaxAI/MiniMax-H3",
        "revision": next(iter(revisions)),
        "files": len(parts),
        "bytes": sum(f.stat().st_size for f in parts),
        "verification": "All local HF download metadata revisions + file presence and size; not a full weight rehash.",
    }
    data = {
        "machine": machine,
        "commits": commits,
        "magi_checkpoints": magi,
        "h3_checkpoint": h_meta,
        "sg": packages("sg"),
        "omni": packages("vllm_omni"),
        "sol_interface_sha256": digest((LOCAL / "sol_attn_lse/sol_attn/interface.py").read_bytes()),
        "binaries": {
            b: output(LOCAL / "bin" / b, "-version").splitlines()[0] for b in ("ffmpeg", "ffprobe")
        },
        "prompts_sha256": digest((ROOT / "prompts/manifest.json").read_bytes()),
        "plan_sha256": digest((ROOT / "config.json").read_bytes()),
    }
    save(RAW / "environment.json", data)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
