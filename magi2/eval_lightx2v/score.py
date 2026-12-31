"""Native comparisons. Uses the same audio, YUV and flow definitions as A1/B1."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RBA = ROOT.parent / "eval_rba_sparse"
H3 = ROOT.parent / "eval_complex_h3"
sys.path.insert(0, str(H3))
import metrics as a1


def read(path):
    return json.loads(path.read_text())


def store(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    temp.replace(path)


@cache
def verified(folder, key):
    path = folder / "native" / f"{key}.mp4"
    meta = read(folder / "raw" / f"{key}.json")
    with path.open("rb") as fp:
        assert (
            hashlib.file_digest(fp, "sha256").hexdigest() == meta["streams"]["sha256"]
        ), key
    return path, meta


@cache
def network():
    import lpips

    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    return lpips.LPIPS(net="alex", version="0.1", verbose=False).cpu().eval()


@torch.inference_mode()
def perceptual(video, ref, frames, height):
    # Do not resize H3 to the MAGI canvas. Compare it to H3 BF16 at its own fps.
    model = network()
    caps = [cv2.VideoCapture(str(p)) for p in (video, ref)]
    distances = []
    try:
        for start in range(0, frames, 4):
            batch = []
            for cap in caps:
                rgb = []
                for _ in range(min(4, frames - start)):
                    ok, bgr = cap.read()
                    assert ok and bgr.shape == (height, 1280, 3)
                    rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                tensor = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2)
                batch.append(tensor.float().div_(127.5).sub_(1))
            distances.extend(model(*batch).flatten().tolist())
    finally:
        for cap in caps:
            cap.release()
    assert len(distances) == frames and np.isfinite(distances).all()
    return {
        "lpips": round(float(np.mean(distances)), 6),
        "lpips_by_frame": [round(x, 6) for x in distances],
    }


def assess(folder, key, ref_folder, ref_key, time_s):
    path, row = verified(folder, key)
    ref_path, reference = verified(ref_folder, ref_key)
    assert row["prompt_sha256"] == reference["prompt_sha256"]
    assert row["seed"] == reference["seed"] == 42
    if row.get("image_sha256"):
        assert row["image_sha256"] == reference["image_sha256"]
    v = row["streams"]["video"]
    for field in ("nb_read_frames", "avg_frame_rate", "width", "height"):
        assert str(v[field]) == str(reference["streams"]["video"][field])
    n = int(v["nb_read_frames"])
    scene = row["scene"]
    sec = int(row.get("sec", row.get("seconds")))
    group = row["group"]
    ident = {
        "id": key,
        "group": group,
        "scene": scene,
        "seconds": sec,
        "reference": ref_key,
        "sha256": row["streams"]["sha256"],
        "reference_sha256": reference["streams"]["sha256"],
        "prompt_sha256": row["prompt_sha256"],
        "source": folder.name,
        "frames": n,
        "time_s": time_s,
    }
    out = ROOT / "scores" / f"{key}.json"
    if out.exists():
        prior = read(out)
        assert all(prior[k] == value for k, value in ident.items())
        return
    pcm = a1.pcm(path)
    image = H3 / "prompts" / f"{scene}.png" if scene in ("P11", "P12") else None
    motion = a1.motion(path, image, v)
    relative = {}
    if key != ref_key:
        relative = a1.compare(path, ref_path, pcm, native=True)
        relative.update(perceptual(path, ref_path, n, int(v["height"])))
    store(
        out, dict(ident, motion=motion, audio=a1.audio_profile(pcm), metrics=relative)
    )
    print(
        key, "vs", ref_key, relative.get("psnr_db"), relative.get("lpips"), flush=True
    )


def score_h3():
    for row in csv.DictReader((H3 / "measurements.csv").open(encoding="utf-8-sig")):
        if (
            row["group"] in ("H4", "HS")
            and row["target"] == "720"
            and row["source"] == "new"
            and (
                int(row["seconds"]) == 5
                or (
                    int(row["seconds"]) == 10
                    and row["scene"] in ("P02", "P05", "P10", "P11")
                )
            )
        ):
            key = row["id"]
            assert verified(H3, key)[1]["streams"]["sha256"] == row["file_sha256"]
            assess(H3, key, H3, "H4_" + key.split("_", 1)[1], float(row["time"]))


def score_magi():
    for path in sorted((ROOT / "raw").glob("*.json")):
        r = read(path)
        if r["role"] not in ("first", "panel") or r["target"] != 720 or r["sec"] > 15:
            continue
        ref = f"B8_{r['scene']}_{r['sec']}s_720"
        if not (ROOT / "native" / (ref + ".mp4")).is_file():
            continue
        assess(ROOT, r["id"], ROOT, ref, r["ranks"][0]["time_s"])
    for row in csv.DictReader((RBA / "measurements.csv").open(encoding="utf-8-sig")):
        if (
            row["group"] not in ("P", "SF", "P15")
            or row["source"] != "B1"
            or row["target"] != "720"
            or row["repeat"]
            or row["prime"]
            or row["sec"] not in ("5", "10", "15")
        ):
            continue
        ref = f"B8_{row['scene']}_{row['sec']}s_720"
        if (ROOT / "native" / (ref + ".mp4")).is_file():
            assert verified(RBA, row["id"])[1]["streams"]["sha256"] == row["sha256"]
            assess(RBA, row["id"], ROOT, ref, float(row["time_s"]))


def speech():
    import speech as original
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from huggingface_hub import snapshot_download

    scripts = dict(
        original.SCRIPT, WOK=("en", "Watch out—extra spicy, fresh off the flame!")
    )
    model = WhisperModel(
        snapshot_download(
            original.MODEL,
            revision=original.REVISION,
            allow_patterns=["*.bin", "*.json", "*.txt"],
        ),
        compute_type="int8",
        device="cpu",
        cpu_threads=6,
    )
    dest = ROOT / "speech.json"
    data = (
        read(dest)
        if dest.exists()
        else {
            "model": original.MODEL,
            "revision": original.REVISION,
            "language_only": True,
            "scripts": scripts,
            "vad": original.VAD,
            "results": {},
        }
    )
    for file in sorted((ROOT / "scores").glob("*.json")):
        r = read(file)
        if r["scene"] not in scripts:
            continue
        key = r["id"]
        if key in data["results"] and data["results"][key]["sha256"] == r["sha256"]:
            continue
        path = ROOT.parent / r["source"] / "native" / (key + ".mp4")
        audio = subprocess.check_output(
            [
                a1.FF,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ]
        )
        pcm = np.frombuffer(audio, "<f4")
        lang, text = scripts[r["scene"]]
        settings = {
            "language": lang,
            "beam_size": 5,
            "temperature": 0,
            "word_timestamps": True,
            "condition_on_previous_text": False,
        }
        segs = list(model.transcribe(pcm, vad_filter=False, **settings)[0])
        observed = "".join(s.text for s in segs).strip()
        activity = get_speech_timestamps(
            pcm, VadOptions(**original.VAD, speech_pad_ms=0)
        )
        data["results"][key] = {
            "sha256": r["sha256"],
            "text": observed,
            "cer": original.cer(text, observed),
            "words": [
                [round(w.start, 3), round(w.end, 3), w.word]
                for s in segs
                for w in s.words
            ],
            "activity_s": [
                [round(s[k] / 16000, 3) for k in ("start", "end")] for s in activity
            ],
        }
        store(dest, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["h3", "magi", "speech"])
    args = ap.parse_args()
    for step in args.steps:
        {"h3": score_h3, "magi": score_magi, "speech": speech}[step]()
