"""Rebuild an isolated node from pinned public repos, releases and the B1 lock files.

Run inside the HF Python environment. Download / install only; no GPU work.
An existing checkpoint directory is acceptable but is verified before use.
"""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from measure import CONFIG, HERE, save, sha

FI = "1a40e826367b9f0923c3fd18dc03d88633653205"
REPOS = {
    "RBA-MAGI-2": ("DAGroup-PKU", "upstream"),
    "sglang": ("sgl-project", "repos/sglang"),
    "Sana": ("NVlabs", "repos/Sana"),
    "vllm-omni": ("vllm-project", "repos/vllm-omni"),
    "flashinfer": ("flashinfer-ai", "fi"),
}


def run(*args, **kw):
    return subprocess.run(args, check=True, **kw)


def repos(work):
    for name, (org, directory) in REPOS.items():
        rev = FI if name == "flashinfer" else CONFIG["engines"][name]
        dest = work / directory
        if not dest.is_dir():
            run(
                "gh",
                "repo",
                "clone",
                f"{org}/{name}",
                dest,
                "--",
                "--filter=blob:none",
                "--no-checkout",
            )
            run("git", "-C", dest, "checkout", "--detach", rev)
        assert (
            subprocess.check_output(
                ["git", "-C", dest, "rev-parse", "HEAD"], text=True
            ).strip()
            == rev
        )
    run("python3", HERE / "port.py", work)


def weights(work):
    from huggingface_hub import snapshot_download

    root = work / "ckpt"
    manifest = {}
    for name, r in json.loads(
        (HERE.parent / "results/ckpt_manifest.json").read_text()
    ).items():
        if not isinstance(r, dict):
            continue
        assert r["revision"] == CONFIG["checkpoints"][r["repo_id"]]
        allowed = {
            "vae": ["Wan2.2_VAE.pth"],
            "ear_vae": ["pretrained_weight/ear_vae_44k.pyt"],
        }
        snapshot_download(
            r["repo_id"],
            revision=r["revision"],
            local_dir=root / name,
            allow_patterns=allowed.get(name),
        )
        manifest[name] = {"repo_id": r["repo_id"], "revision": r["revision"]}
    expected = json.loads((HERE / "checksums.json").read_text())

    def check(rel):
        # The A1 manifest includes download duration, not part of the HF repos.
        if rel == "manifest.json":
            return
        p = root / rel
        with p.open("rb") as handle:
            assert [
                p.stat().st_size,
                hashlib.file_digest(handle, "sha256").hexdigest(),
            ] == expected[rel], rel

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check, expected))
    save(root / "manifest.json", manifest)


def environments(work):
    for name, tag in [("rba", "P"), ("sg", "S"), ("vllm_omni", "O")]:
        envs = sorted((HERE / "runs").glob(f"{tag}_*.env.json"))
        if not envs:
            raise RuntimeError(f"No measured environment for {tag}")
        env = json.loads(envs[-1].read_text())
        python = ".".join(env["python"].split(".")[:2])
        venv = work / name
        run("uv", "venv", "--python", python, venv)
        packages = [f"{k}=={v}" for k, v in env["packages"].items() if k != "sol-attn"]
        run(
            "uv",
            "pip",
            "install",
            "--no-deps",
            "--prerelease=allow",
            "--python",
            venv / "bin/python",
            *packages,
        )
    run(
        "uv",
        "pip",
        "install",
        "--python",
        work / "sg/bin/python",
        "--target",
        work / "sol",
        "--no-deps",
        work / "repos/Sana/techniques/sparse_backends",
    )
    file = work / "sol/sol_attn/interface.py"
    code = file.read_bytes()
    assert (
        sha(code) == "2d7cd74f7528f883cb41c23b3ac6a1f6b7a2ae82eafdef10c198f335af66c378"
    )
    code = code.replace(b"    return output\n", b"    return output, lse\n", 1)
    assert (
        sha(code) == "d4781c3a4e7c05e8f9248e32eddc2d76f82bef098a19cd37df5457485dca513c"
    )
    file.write_bytes(code)
    # Overlay only the two public multi-head MoE components, not a second
    # FlashInfer installation. The PyPI 0.7.8.post1 API lacks quantization.
    site = subprocess.check_output(
        [
            work / "vllm_omni/bin/python",
            "-c",
            "import sysconfig;print(sysconfig.get_path('purelib'))",
        ],
        text=True,
    ).strip()
    overlay = work / "fi.tar"
    run(
        "git",
        "-C",
        work / "fi",
        "archive",
        "-o",
        overlay,
        FI,
        "flashinfer/fused_moe/multi_head_latent_moe",
        "flashinfer/trace/templates/multi_head_latent_moe.py",
    )
    run("tar", "-xf", overlay, "-C", site)
    ffmpeg = subprocess.check_output(
        [
            work / "sg/bin/python",
            "-c",
            "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())",
        ],
        text=True,
    )
    (work / "bin/ffmpeg").symlink_to(ffmpeg.strip())


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("actions", nargs="+", choices=["repos", "weights", "envs"])
    args = parser.parse_args()
    target = args.work.resolve()
    for sub in ("tmp", "bin", "repos"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    for action in args.actions:
        {"repos": repos, "weights": weights, "envs": environments}[action](target)
