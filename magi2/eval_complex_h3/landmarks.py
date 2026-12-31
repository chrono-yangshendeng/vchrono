"""Post-hoc CPU checks on native frames: apparent face scale and visible lip aperture.

The input consists only of the generated characters in P03, P09 and P10.  No
recognition or identity matching. Retain scalar measurements, not landmarks.
"""

import json
import math
import urllib.request
from statistics import median

import cv2
import mediapipe as mp
import numpy as np

from experiment import MAIN, ROOT, digest, plan

MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# Target line windows on the 5 s clock. Camera pans can put either participant
# near the middle, so attribute a side only when BOTH faces are visible.
LINES = {
    "P09": [(0, 1, "R"), (1, 2, "L"), (2, 3, "R"), (3.8, 5, "L")],
    "P10": [(0, 1, "L"), (1, 2, "R"), (2, 3, "L"), (3, 4, "R")],
}


def detect(detector, frame, one):
    """A fixed centre crop gives the initially small P03 face enough detector pixels."""
    h, w = frame.shape[:2]
    if one:
        frame = frame[int(0.07 * h) : int(0.61 * h), int(0.35 * w) : int(0.65 * w)]
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
    result = []
    for landmarks in faces:

        def dist(i, j, points=landmarks):
            return math.hypot(
                (points[i].x - points[j].x) * rgb.shape[1],
                (points[i].y - points[j].y) * h,
            )

        size, lips = dist(10, 152), dist(61, 291)
        if size < 45 or lips < 9:
            continue
        center = landmarks[1].x
        result.append((center, size, dist(13, 14) / lips))
    return sorted(result)


def pair(detector, frame):
    faces = detect(detector, frame, False)
    if len(faces) == 2:
        return faces
    # Retry at a larger scale, only with one detection per overlapping side.
    w = frame.shape[1]
    span = int(w * 0.57)
    faces = []
    for start in [0, w - span]:
        items = detect(detector, frame[:, start : start + span], False)
        if len(items) != 1:
            return []
        x, size, gap = items[0]
        faces.append(((x * span + start) / w, size, gap))
    return faces


def read_frames(detector, job, path):
    one = job["scene"] == "P03"
    stream = cv2.VideoCapture(str(path))
    fps = stream.get(cv2.CAP_PROP_FPS)
    count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
    trace = []
    for i in range(count):
        ok, frame = stream.read()
        assert ok, (path, i)
        faces = detect(detector, frame, True) if one else pair(detector, frame)
        point = [round(i / fps, 4)]
        if one:
            point.append(round(max(f[1] for f in faces), 2) if faces else None)
        elif len(faces) == 2 and faces[1][0] - faces[0][0] > 0.15:
            point.extend(round(f[2], 4) for f in faces)
        else:
            point.extend([None, None])
        trace.append(point)
    stream.release()
    return trace


def summary(job, trace):
    usable = [row for row in trace if row[1] is not None]
    out = {"frames": len(trace), "usable": len(usable)}
    if job["scene"] == "P03":
        first = [v for t, v in usable if t < 0.6]
        last = [v for t, v in usable if 4.4 <= t < 5]
        out["first_last_n"] = [len(first), len(last)]
        if min(len(first), len(last)) >= 6:
            a, b = median(first), median(last)
            out.update(start_px=a, end_px=b, end_over_start=round(b / a, 4))
    else:
        out["windows"] = []
        for a, b, side in LINES[job["scene"]]:
            a, b = (round(s * job["seconds"] / 5, 3) for s in (a, b))
            values = [row[1:] for row in usable if a <= row[0] < b]
            window = {"start": a, "stop": b, "expected": side, "both": len(values)}
            if len(values) >= 6:
                window["p90_left_right"] = np.percentile(values, 90, axis=0).round(4).tolist()
            out["windows"].append(window)
    return out


def main():
    out = ROOT / "landmarks.json"
    entries = {}
    with urllib.request.urlopen(MODEL, timeout=40) as response:
        weights = response.read()
    assert digest(weights) == SHA256
    base = mp.tasks.BaseOptions(model_asset_buffer=weights, delegate=mp.tasks.BaseOptions.Delegate.CPU)
    options = mp.tasks.vision.FaceLandmarkerOptions(base_options=base, num_faces=2)
    data = {
        "method": "Post-hoc, CPU IMAGE mode. P03 crop x=.35–.65 y=.07–.61: largest forehead-to-chin (10 to 152), "
        "ratio of median heights [4.4,5) / [0,0.6). P09/P10: both faces required, ordered by screen x, "
        "nose separation >15% of frame. Try full view then overlapping 57% width side crops if needed. "
        "Aperture = inner lip gap (13 to 14) / mouth width (61 to 291). "
        "Exclude face height <45px or mouth width <9px. At least six valid frames per summary window. "
        "Head pose and visibility affect results. Not phoneme alignment or speaker identification.",
        "mediapipe": mp.__version__,
        "model": MODEL,
        "model_sha256": SHA256,
        "columns": {"P03": ["s", "face_px"], "dialogue": ["s", "left_gap", "right_gap"]},
        "results": entries,
    }
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for j in plan():
            if j["scene"] not in ("P03", "P09", "P10") or j["group"] not in MAIN or j["seconds"] > 10:
                continue
            key = j["id"]
            path = ROOT / "native" / (key + ".mp4")
            sha = digest(path.read_bytes())
            assert sha == json.loads((ROOT / "raw" / (key + ".json")).read_text())["streams"]["sha256"]
            trace = read_frames(detector, j, path)
            stats = summary(j, trace)
            entries[key] = {"sha256": sha, "summary": stats, "trace": trace}
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
            tmp.replace(out)
            print(key, stats["usable"], "/", stats["frames"], stats.get("end_over_start", ""), flush=True)


if __name__ == "__main__":
    main()
