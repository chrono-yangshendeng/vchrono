"""Reuse A1's CPU-only face scale + aperture protocol. No identity matching."""

import argparse
import sys
import urllib.request

import mediapipe as mp

from corpus import A1, clip_path, load, panel_keys, verified
from measure import HERE, save, sha

sys.path.insert(0, str(A1))
import landmarks as a1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    args = parser.parse_args()
    dst = HERE / "faces.json"
    data = (
        load(dst)
        if dst.exists()
        else {
            "model": a1.MODEL,
            "sha256": a1.SHA256,
            "mediapipe": mp.__version__,
            "method": "A1 landmarks.read_frames + summary; scale in px, gap / mouth width; CPU",
            "results": {},
        }
    )
    if args.model:
        from pathlib import Path

        model = Path(args.model).read_bytes()
    else:
        with urllib.request.urlopen(a1.MODEL, timeout=60) as f:
            model = f.read()
    assert sha(model) == a1.SHA256
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=model, delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        num_faces=2,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
        for k in panel_keys(
            ["D", "H", "P", "S4B", "O", "ON", "S", "SF", "SU", "A1M", "A1MD3"]
        ):
            if (
                k.split("_")[1] not in ("P03", "P09", "P10")
                or not clip_path(k).exists()
            ):
                continue
            path, job = verified(k)
            if data["results"].get(k, {}).get("sha256") == job["streams"]["sha256"]:
                continue
            trace = a1.read_frames(detector, job, path)
            summary = a1.summary(job, trace)
            data["results"][k] = {
                "sha256": job["streams"]["sha256"],
                "summary": summary,
                "trace": trace,
            }
            save(dst, data)
            print(k, summary["usable"], "/", summary["frames"], flush=True)


if __name__ == "__main__":
    main()
