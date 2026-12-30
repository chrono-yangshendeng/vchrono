"""Incremental CPU postprocessing. Do not keep the allocation for this step."""

import argparse
import fcntl
import json
import os
import time
import traceback

from compose import panel, render
from experiment import plan
from metrics import OUT, score
from run import LOG, RAW, utc


def active():
    lock = LOG / "allocation.lock"
    if not lock.exists():
        return False
    with lock.open() as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = sorted(plan(), key=lambda j: j["group"] not in ("M", "H4"))
    done, failed, panels = set(), set(), set()
    os.nice(10)
    while True:
        running = args.follow and active()
        for j in rows:
            key = j["id"]
            if key in done or key in failed or not (RAW / (key + ".json")).is_file():
                continue
            try:
                score(j)
                if "deep" in j["purposes"] or "panel" in j["purposes"]:
                    render(j)
                    pair = j["scene"], j["seconds"]
                    if pair not in panels and panel(*pair):
                        print(utc(), "grid and masked contact", *pair, flush=True)
                        panels.add(pair)
                if (
                    j["group"] in ("M", "H4", "H1", "H2")
                    or json.loads((OUT / (key + ".json")).read_text())["relative"]
                ):
                    done.add(key)
            except Exception:  # noqa: BLE001 - isolate per-clip errors and fail the batch at exit.
                traceback.print_exc()
                failed.add(key)
        if not running:
            break
        time.sleep(12)
    print(utc(), "scored", len(done), "panels", len(panels), "failures", sorted(failed), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
