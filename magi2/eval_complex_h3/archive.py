"""Create or unpack hash-checked subsets. Logs and operator paths are never exported."""

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from experiment import ROOT, plan

TRANSFER = ROOT / "transfer"
DIRS = ("raw", "scores", "native", "masters", "clips", "review", "sheets", "grids", "details")
ALLOW = re.compile(r"^(?:" + "|".join(DIRS) + r")/[A-Za-z0-9_-]+\.(?:mp4|json|csv\.gz|png)$")


def checksum(file):
    with file.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def pack(label, dirs, only):
    assert re.fullmatch(r"[A-Za-z0-9_-]+", label)
    TRANSFER.mkdir(exist_ok=True)
    out = TRANSFER / f"{label}.zip"
    tmp = out.with_suffix(".part")
    files = []
    rows = plan()
    extra = ROOT / "raw" / "controls.json"
    if extra.exists():
        rows.extend(json.loads(extra.read_text()))
    known = {j["id"] for j in rows if (ROOT / "raw" / (j["id"] + ".json")).exists()}
    for folder in dirs:
        for file in sorted((ROOT / folder).glob("*")):
            name = file.relative_to(ROOT).as_posix()
            if not ALLOW.fullmatch(name) or not file.is_file() or file.is_symlink():
                continue
            if folder in ("native", "masters", "clips", "scores") and file.stem not in known:
                continue
            if only and not re.search(only, name):
                continue
            files.append((name, file))
    assert files, label
    with zipfile.ZipFile(tmp, "w") as archive:
        for name, file in files:
            archive.write(
                file,
                name,
                compress_type=zipfile.ZIP_DEFLATED if name.endswith(".json") else zipfile.ZIP_STORED,
            )
        archive.writestr("checksums.json", json.dumps({name: checksum(f) for name, f in files}))
    tmp.replace(out)
    print(out.name, len(files), out.stat().st_size, checksum(out), flush=True)


def unpack(file, sha):
    if checksum(file) != sha:
        raise ValueError("Bundle SHA-256 does not match")
    with zipfile.ZipFile(file) as archive:
        hashes = json.loads(archive.read("checksums.json"))
        for name, expected in hashes.items():
            if not ALLOW.fullmatch(name):
                raise ValueError(f"unexpected file {name}")
            dst = ROOT / name
            assert not dst.is_symlink() and dst.resolve().parent.parent == ROOT
            dst.parent.mkdir(exist_ok=True)
            if dst.exists() and checksum(dst) == expected:
                continue
            tmp = dst.with_suffix(".tmp")
            with archive.open(name) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            assert checksum(tmp) == expected, name
            tmp.replace(dst)
    print(f"{file.name}: {len(hashes)} hashes verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    cmd = ap.add_subparsers(required=True)
    create = cmd.add_parser("pack")
    create.add_argument("label")
    create.add_argument("dirs", nargs="+", choices=DIRS)
    create.add_argument("--only")
    extract = cmd.add_parser("unpack")
    extract.add_argument("file", type=Path)
    extract.add_argument("sha")
    args = ap.parse_args()
    if hasattr(args, "label"):
        pack(args.label, args.dirs, args.only)
    else:
        unpack(args.file, args.sha)
