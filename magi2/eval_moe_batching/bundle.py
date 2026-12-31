"""Export a single allow-listed transfer archive without models, CPU paths or logs."""

import argparse
import os
import tarfile
from pathlib import Path

from check_env import sha
from run import load


def files(root, mode):
    if mode == "metrics":
        yield root / "omni_guard.json"
        for p in sorted((root / "sessions").glob("*_s?_*.json")):
            if ".plan." not in p.name:
                yield p
    for directory in sorted((root / "raw").iterdir()):
        if not (directory / "begin.json").exists():
            continue
        if not ((directory / "complete.json").exists() or (directory / "failed.json").exists()):
            continue
        info = load(directory / "begin.json")["job"]
        assert info["id"] == directory.name
        if mode == "metrics":
            if not (directory / "meter.json").exists():
                continue
            for child in sorted(directory.iterdir()):
                if (
                    child.suffix in {".json", ".gz"} or child.name.startswith("counts-")
                ) and not child.name.startswith("."):
                    yield child
        elif mode == "quality" and info["latents"] and (directory / "complete.json").exists():
            for scene in info["prompts"]:
                yield directory / f"{scene}.npz"
                yield directory / f"{scene}.mp4"
            for name in ("streams.json", "begin.json", "complete.json"):
                yield directory / name
        elif (
            mode == "clips"
            and info["kind"] == "test"
            and info["repeat"] == 1
            and (directory / "complete.json").exists()
        ):
            yield directory / "P02.mp4"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("quality", "metrics", "clips"))
    ap.add_argument("label")
    opt = ap.parse_args()
    assert opt.label.isalnum()
    root = Path(os.environ["TRACK_C"])
    dest = root / f"{opt.label}.tgz"
    tmp = dest.with_suffix(".part")
    with tarfile.open(tmp, "x:gz", compresslevel=3) as out:
        for p in files(root, opt.mode):
            assert p.is_file() and not p.is_symlink()
            out.add(p, arcname=str(p.relative_to(root)), recursive=False)
    tmp.replace(dest)
    print("TRANSFER", dest.name, dest.stat().st_size, sha(dest))
