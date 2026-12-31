"""Shard-parallel CPU invocation of the pinned LightX2V converter."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

from experiment import BF16, FP8, INPUTS, LIGHT, OUT, digest, save

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(LIGHT / "tools/convert/quantize"))
import quantize_magi2 as q


def verify(path):
    return str(path.relative_to(FP8)), [path.stat().st_size, digest(path)]


def convert(n, resume):
    checks = json.loads((INPUTS / "checksums.json").read_text())
    assert json.loads((OUT / "bf16.json").read_text()) == checks
    assert all((BF16 / asset).is_file() for asset in q.REQUIRED_ASSETS)
    shards, indexes = {}, {}
    for component in q.COMPONENTS:
        indexes[component], planned = q.plan_component(BF16, component)
        shards.update(planned)
    marker, jobs = q.prepare_output(BF16, FP8, shards, resume)
    devices = ["cpu"] * n
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        work = [
            pool.submit(q.quantize_shards, rank, BF16, FP8, jobs, devices)
            for rank in range(n)
        ]
        for future in work:
            future.result()
    q.copy_assets(BF16, FP8, shards)
    for component, index in indexes.items():
        save(FP8 / component / q.INDEX, index)
    for rel, header in shards.items():
        assert q.read_header(FP8 / rel) == header
    marker.unlink()
    print("FP8_COMPLETE", flush=True)
    with ThreadPoolExecutor(8) as pool:
        save(OUT / "fp8.json", dict(pool.map(verify, (FP8 / rel for rel in shards))))
    print("FP8_HASHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    convert(args.workers, args.resume)
