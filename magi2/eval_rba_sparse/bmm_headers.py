"""Prefetch the public, hash-checked FlashInfer 0.7.8 MoE sort build inputs.

The Mixed W4A16 path compiles moe_utils locally. Only the export interface
headers from this particular BMM release are needed, not the whole cubin wheel.
"""

import argparse
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local/"
RELEASE = "4a17a7ff1cb57434a98c9979c5528c271e252fa1/batched_gemm-389ee97-4d954ad"
MANIFEST = "f00c6aa3a29da7c4235425697bf5920059aec1326de932c5dc41dce548e620ef"
PREFIX = "include/trtllmGen_bmm_export/"


def prepare(root, offline):
    base = root / RELEASE

    def checked(name, digest):
        dest = base / name
        assert dest.resolve().is_relative_to(base.resolve())
        if dest.is_file():
            data = dest.read_bytes()
        else:
            if offline:
                raise FileNotFoundError(dest)
            with urllib.request.urlopen(
                f"{BASE}{RELEASE}/{name}", timeout=70
            ) as response:
                data = response.read()
        assert hashlib.sha256(data).hexdigest() == digest, name
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return data

    manifest = checked("checksums.txt", MANIFEST)
    inputs = {}
    for row in manifest.decode().splitlines():
        digest, name = row.split()
        if name.startswith(PREFIX) and name.endswith(".h"):
            inputs[name] = digest
    assert len(inputs) == 17
    with ThreadPoolExecutor(4) as pool:
        headers = list(pool.map(checked, inputs.keys(), inputs.values()))
    print(len(headers), "headers verified;", sum(map(len, headers)), "header bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="FlashInfer cubins cache root")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.offline)
