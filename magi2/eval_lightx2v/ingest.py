"""Import one checked snapshot. Never overwrite an earlier observation."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from experiment import HERE, digest


def unpack(src, sha):
    if digest(src) != sha:
        raise ValueError("archive hash mismatch")
    files = set()
    valid = {
        "runs": ".json",
        "logs": ".log",
        "traces": ".csv.gz",
        "tests": ".json",
        "raw": ".json",
        "native": ".mp4",
        "config": ".json",
    }
    with tarfile.open(src, "r:") as archive:
        for member in archive:
            p = Path(member.name)
            assert member.isfile() and not p.is_absolute() and ".." not in p.parts
            assert member.name not in files and (
                member.name in ("machine.json", "bf16.json", "fp8.json")
                or (len(p.parts) == 2 and p.name.endswith(valid[p.parts[0]]))
            )
            files.add(member.name)
            dest = HERE / p
            assert dest.resolve().is_relative_to(HERE) and not dest.is_symlink()
            dest.parent.mkdir(exist_ok=True, parents=True)
            buf = archive.extractfile(member).read()
            if dest.is_file():
                if hashlib.sha256(buf).hexdigest() != digest(dest):
                    raise ValueError(f"conflicting observations: {p}")
            else:
                with dest.open("xb") as f:
                    f.write(buf)
    assert json.loads((HERE / "bf16.json").read_text()) == json.loads(
        (HERE.parent / "eval_rba_sparse/checksums.json").read_text()
    )
    for name in files:
        if name.startswith("native/"):
            r = json.loads((HERE / "raw" / (Path(name).stem + ".json")).read_text())
            assert digest(HERE / name) == r["streams"]["sha256"]
        if name.startswith("runs/"):
            r = json.loads((HERE / name).read_text())
            assert digest(HERE / "traces" / (r["run"] + ".csv.gz")) == r["trace_sha"]
    print(src.name, len(files), "members verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("sha")
    args = parser.parse_args()
    unpack(args.src, args.sha)
