"""Decode all samples and validate the published metrics without a GPU."""
import argparse
import array
import json
import math
import re
import subprocess
import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent / "compare_videos"


def decode(ffmpeg, path):
    cmd = [ffmpeg, "-nostdin", "-nostats", "-xerror", "-i", str(path),
           "-map", "0:a:0", "-ar", "44100", "-ac", "2", "-f", "s16le", "pipe:1",
           "-map", "0:v:0", "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, check=True)
    samples = array.array("h", result.stdout)
    if sys.byteorder != "little":
        samples.byteswap()
    log = result.stderr.decode(errors="replace")
    frames = int(re.findall(r"frame=\s*(\d+)", log)[-1])
    expected = 125 if path.name.startswith("08") else 250
    if path.name.startswith("00"):
        expected = 249  # The six-way composite ends one frame early.
    if frames != expected or len(samples) < 44100 * 2 * 9.9:
        raise ValueError(f"Incomplete streams in {path.name}")
    return samples


def compare(ffmpeg, path, ref, pcm, baseline):
    cmd = [ffmpeg, "-nostdin", "-nostats", "-xerror", "-i", str(path), "-i", str(ref),
           "-lavfi", "[0:v]scale=1280:720:flags=bicubic,fps=25,split=2[a][b];"
           "[1:v]split=2[c][d];[a][c]ssim;[b][d]psnr", "-f", "null", "-"]
    log = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    xy = xx = yy = 0
    for x, y in zip(pcm, baseline):
        xy += x * y
        xx += x * x
        yy += y * y
    return {
        "psnr_db": round(float(re.search(r"average:([\d.]+)", log)[1]), 2),
        "ssim": round(float(re.search(r"All:([\d.]+)", log)[1]), 4),
        "pcm_cos": round(xy / math.sqrt(xx * yy), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    ffmpeg = parser.parse_args().ffmpeg
    metrics = json.loads((MEDIA / "quality_metrics.json").read_text())
    ref = MEDIA / "01_lossless_bf16_vllm_r20.mp4"
    baseline = decode(ffmpeg, ref)
    decode(ffmpeg, MEDIA / "00_side_by_side_6way_grid.mp4")
    for key, expected in sorted(metrics.items()):
        path = MEDIA / (key + ".mp4")
        if path == ref:
            continue
        actual = compare(ffmpeg, path, ref, decode(ffmpeg, path), baseline)
        print(key, actual)
        if actual != expected:
            raise ValueError(f"Expected {expected} for {key}")
    print("Verified all nine video files and seven comparisons.")


if __name__ == "__main__":
    main()
