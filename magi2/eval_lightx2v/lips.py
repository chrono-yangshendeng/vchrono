"""Apply the A1 scale/aperture protocol. No identification or speaker matching."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import mediapipe as mp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "eval_complex_h3"))
import landmarks


def main(weights):
    if weights:
        model = Path(weights).read_bytes()
    else:
        with urllib.request.urlopen(landmarks.MODEL, timeout=60) as f:
            model = f.read()
    assert hashlib.sha256(model).hexdigest() == landmarks.SHA256
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=model, delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        num_faces=2,
    )
    dest = ROOT / "faces.json"
    data = (
        json.loads(dest.read_text())
        if dest.exists()
        else {
            "model": landmarks.MODEL,
            "sha256": landmarks.SHA256,
            "version": mp.__version__,
            "method": "A1 CPU IMAGE mode. Face height in px (P03) or left/right gap over lip width.",
            "results": {},
        }
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
        for p in sorted((ROOT / "scores").glob("*.json")):
            r = json.loads(p.read_text())
            if r["scene"] not in ("P03", "P09", "P10"):
                continue
            key = r["id"]
            path = ROOT.parent / r["source"] / "native" / (key + ".mp4")
            if data["results"].get(key, {}).get("sha256") == r["sha256"]:
                continue
            with path.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == r["sha256"]
            trace = landmarks.read_frames(detector, r, path)
            summary = landmarks.summary(r, trace)
            data["results"][key] = {
                "sha256": r["sha256"],
                "summary": summary,
                "trace": trace,
            }
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
            tmp.replace(dest)
            print(key, summary["usable"], "/", summary["frames"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:] or [None])
