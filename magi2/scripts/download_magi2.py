import json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path("/data/vchrono_magi2/ckpt")
ROOT.mkdir(parents=True, exist_ok=True)
manifest = {}
lock = json.loads((Path(__file__).resolve().parents[1] / "results/ckpt_manifest.json").read_text())

def dl_repo(name, repo_id, local_dir, allow_patterns=None, max_workers=8):
    t0 = time.time()
    print(f"[{name}] starting {repo_id} -> {local_dir}", flush=True)
    assert lock[name]["repo_id"] == repo_id
    rev = lock[name]["revision"]
    snapshot_download(
        repo_id=repo_id,
        revision=rev,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        max_workers=max_workers,
    )
    dt = time.time() - t0
    print(f"[{name}] DONE rev={rev} in {dt:.1f}s", flush=True)
    return name, {"repo_id": repo_id, "revision": rev, "elapsed_s": round(dt, 2)}

tasks = [
    ("base", "sand-ai/MAGI-2", ROOT / "base", None, 12),
    ("text_encoder", "Qwen/Qwen3.5-27B", ROOT / "text_encoder", None, 6),
    ("turbo_vae", "sand-ai/MAGI-2-TurboVAED", ROOT / "turbo_vae", None, 4),
    ("vae", "Wan-AI/Wan2.2-TI2V-5B", ROOT / "vae", ["Wan2.2_VAE.pth"], 2),
    ("ear_vae", "earlab/EAR_VAE", ROOT / "ear_vae", ["pretrained_weight/ear_vae_44k.pyt"], 2),
]

t_all = time.time()
with ThreadPoolExecutor(max_workers=5) as ex:
    futs = [ex.submit(dl_repo, *t) for t in tasks]
    for fut in futs:
        name, rec = fut.result()
        manifest[name] = rec

required = [
    ROOT / "base/model.safetensors.index.json",
    ROOT / "base/audio_latent_stats.safetensors",
    ROOT / "text_encoder/config.json",
    ROOT / "vae/Wan2.2_VAE.pth",
    ROOT / "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ROOT / "turbo_vae/config.json",
]
for p in required:
    assert p.exists() and p.stat().st_size > 0, f"Missing {p}"

manifest["total_elapsed_s"] = round(time.time() - t_all, 2)
(ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))

print("ALL DOWNLOADS VERIFIED OK", flush=True)
