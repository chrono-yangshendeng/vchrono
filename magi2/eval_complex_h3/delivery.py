"""Audit normalized 720p deliverables separately from the native benchmark."""

import argparse
import json
import os
import subprocess
import time

from compose import MASTERS, render
from experiment import digest, plan
from postprocess import active
from run import BIN, RAW, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true")
    args = ap.parse_args()
    os.nice(10)
    records = RAW / "delivery.json"
    ledger = json.loads(records.read_text()) if records.exists() else {}
    rows = [j for j in plan() if j["requested_short_edge"] == 720]
    while True:
        running = args.follow and active()
        for j in rows:
            key = j["id"]
            src = RAW / f"{key}.json"
            if not src.exists():
                continue
            file = MASTERS / f"{key}.mp4"
            sha = json.loads(src.read_text())["streams"]["sha256"]
            if file.exists() and ledger.get(key, {}).get("native_sha256") == sha:
                continue
            if {"panel", "deep"}.intersection(j["purposes"]) and not file.exists() and running:
                continue  # postprocess owns the panel master while the acquisition is active
            render(j, proxy=False)
            streams = json.loads(
                subprocess.check_output(
                    [
                        str(BIN / "ffprobe"),
                        "-v",
                        "error",
                        "-count_frames",
                        "-of",
                        "json",
                        "-show_entries",
                        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,sample_rate,channels",
                        str(file),
                    ]
                )
            )["streams"]
            (v,) = [s for s in streams if s["codec_type"] == "video"]
            (a,) = [s for s in streams if s["codec_type"] == "audio"]
            assert (v["width"], v["height"], v["avg_frame_rate"]) == (1280, 720, "25/1")
            assert int(v["nb_read_frames"]) == 25 * j["seconds"]
            assert int(a["sample_rate"]) == 44100 and a["channels"] == 2 and int(a["nb_read_frames"]) > 0
            assert abs(float(a["duration"]) - j["seconds"]) <= 0.05
            ledger[key] = {
                "native_sha256": sha,
                "master_sha256": digest(file.read_bytes()),
                "video": v,
                "audio": a,
            }
            save(records, ledger)
            print(key, "720p delivery verified", len(ledger), flush=True)
        if not running:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
