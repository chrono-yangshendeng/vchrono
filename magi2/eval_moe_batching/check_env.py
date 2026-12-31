"""CPU-only preparation. Freeze the public inputs, or verify/stage an existing snapshot.

No downloads. Set TRACK_C to the shared output directory and C_LOCAL to the
node-local benchmark root. Never run a GPU process from this script.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = Path(os.getenv("C_LOCAL", "/data/vchrono_magi2"))
SG = "4775d5672993396156efed5e87f1d007e8715b3a"
OMNI = "1588450c5eb89ad5d6827d4c22f6a9ae36e339a9"
SOL_SHA = "d4781c3a4e7c05e8f9248e32eddc2d76f82bef098a19cd37df5457485dca513c"


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def sha(filename):
    with filename.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(dest):
    parent = HERE.parent
    prompt_dir = parent / "eval_complex_h3/prompts"
    prompts = {}
    for entry in json.loads((prompt_dir / "manifest.json").read_text()):
        if entry["first_frame"] or entry["seconds"] not in (5, 10):
            continue
        p = entry["magi"]
        text = (prompt_dir / p["file"]).read_text().strip()
        assert hashlib.sha256(text.encode()).hexdigest() == p["prompt_sha256"]
        prompts[f"{entry['scene']}_{entry['seconds']}"] = {
            "text": text,
            "sha256": p["prompt_sha256"],
            "seed": 40 + int(entry["scene"][1:]),
        }
    revisions = json.loads((parent / "revisions.json").read_text())["setup_envs_cmp"]
    assert revisions["sglang"] == SG and revisions["vllm-omni"] == OMNI
    save(
        dest,
        {
            "engines": revisions,
            "prompts": prompts,
            "manifest": json.loads((parent / "results/ckpt_manifest.json").read_text()),
            "files": json.loads((parent / "eval_rba_sparse/checksums.json").read_text()),
        },
    )


def stage(snapshot, dest, inputs, deadline):
    """Copy once to NVMe, checking size and digest in the same pass."""
    expected = {k: v for k, v in inputs["files"].items() if k != "manifest.json"}
    dest.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest).free < sum(v[0] for k, v in expected.items() if not (dest / k).is_file()):
        raise RuntimeError("Insufficient staging space")

    def wait_for(path):
        while not path.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(path.name)
            time.sleep(3)

    def verify_one(rel):
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(rel)
        src, target = snapshot / rel, dest / rel
        size, digest = expected[rel]
        if target.is_file():
            if target.stat().st_size != size or sha(target) != digest:
                raise ValueError(f"Unexpected existing file: {rel}")
            return
        wait_for(src)
        if src.stat().st_size != size:
            raise ValueError(f"Source size mismatch: {rel}")
        target.parent.mkdir(exist_ok=True, parents=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.partial")
        h = hashlib.sha256()
        with src.open("rb") as inp, tmp.open("xb") as out:
            while block := inp.read(8 << 20):
                h.update(block)
                out.write(block)
        if tmp.stat().st_size != size or h.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {rel}")
        tmp.replace(target)
        print("verified", rel, size, flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify_one, sorted(expected)))
    wait_for(snapshot / "manifest.json")
    actual = json.loads((snapshot / "manifest.json").read_text())
    for name, item in inputs["manifest"].items():
        if isinstance(item, dict):
            for k in ("repo_id", "revision"):
                assert actual[name][k] == item[k]
    save(dest / "manifest.json", actual)
    return {
        "files": len(expected),
        "bytes": sum(v[0] for v in expected.values()),
        "manifest": actual,
        "check": "SHA256 vs eval_rba_sparse/checksums.json",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=1800)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        root = Path(os.environ["TRACK_C"])
        slot = int(os.environ["TRACK_SLOT"])
        t0 = time.monotonic()
        checked = stage(
            root / "weights",
            LOCAL / "stage/ckpt",
            json.loads((HERE / "inputs.json").read_text()),
            t0 + args.wait_seconds,
        )
        save(root / f"ready{slot}.json", dict(**checked, elapsed_s=time.monotonic() - t0))
        print("STAGE_OK", checked["files"], checked["bytes"])
