"""Score native bitstreams on CPU. Keep per-frame traces and explicit reference IDs."""

import argparse
import json
import os
import subprocess
import sys
from functools import cache

import cv2
import numpy as np

from corpus import clip_path, panel_keys, verified
from measure import HERE, save

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(HERE.parent / "eval_complex_h3"))
import metrics as a1

NATIVE = HERE / "native"
SCORES = HERE / "scores"
PANEL_GROUPS = (
    "A1M",
    "A1MD3",
    "D",
    "V",
    "H",
    "P",
    "S4B",
    "S4G",
    "O",
    "ON",
    "R4B",
    "R4G",
    "S",
    "SO",
    "SF",
    "SU",
    "L",
    "OX",
    "OS",
    "ONS",
)


@cache
def net():
    import lpips
    import torch

    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    return lpips.LPIPS(net="alex", version="0.1", verbose=False).cpu().eval()


def perceptual(left, right, count):
    import torch

    model = net()
    caps = [cv2.VideoCapture(str(p)) for p in (left, right)]
    distances = []
    try:
        with torch.inference_mode():
            for start in range(0, count, 4):
                batch = min(4, count - start)
                images = []
                for cap in caps:
                    frames = []
                    for _ in range(batch):
                        ok, bgr = cap.read()
                        assert ok and bgr.shape == (720, 1280, 3)
                        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
                    images.append(x.float().div_(127.5).sub_(1))
                distances.extend(model(*images).flatten().tolist())
    finally:
        for cap in caps:
            cap.release()
    assert len(distances) == count and np.isfinite(distances).all()
    return {
        "lpips": round(float(np.mean(distances)), 6),
        "lpips_by_frame": [round(d, 6) for d in distances],
    }


def score(key):
    path, row = verified(key)
    group = row["group"]
    if not row["panel"] or group not in PANEL_GROUPS:
        return
    dst = SCORES / f"{key}.json"
    samples = a1.pcm(path)
    if dst.exists():
        data = json.loads(dst.read_text())
        assert data["sha256"] == row["streams"]["sha256"]
    else:
        data = {
            "id": key,
            "sha256": row["streams"]["sha256"],
            "refs": {},
            "motion": a1.motion(path, None, row["streams"]["video"]),
            "audio": a1.audio_profile(samples),
        }
        save(dst, data)
    ref_groups = ["D"]
    if group == "A1MD3" or group in ("P", "H"):
        ref_groups.append("A1M")
    if group == "P":
        ref_groups.append("H")
    # Swap the reference, not the footage: proximity to D alone favors
    # implementations that share D's numerics and initial noise convention.
    if group in ("H", "P", "S4B", "ON", "OX", "OS", "ONS"):
        ref_groups.append("O")
    if group == "ONS":
        ref_groups.append("ON")
    if group in ("H", "P", "S4B", "SF", "SO", "SU"):
        ref_groups.append("S")
    if group == "S4B":
        ref_groups.append("A1MD3")
    for rg in ref_groups:
        ref_key = rg + key[len(group) :]
        if rg == group or not clip_path(ref_key).exists():
            continue
        ref_path, ref = verified(ref_key)
        for field in ("prompt_sha256", "seed", "seconds", "size", "fps", "steps"):
            assert row[field] == ref[field]
        count = int(row["streams"]["video"]["nb_read_frames"])
        assert int(ref["streams"]["video"]["nb_read_frames"]) == count
        if ref_key in data["refs"]:
            assert data["refs"][ref_key]["sha256"] == ref["streams"]["sha256"]
            continue
        comp = a1.compare(path, ref_path, samples, native=True)
        comp.update(sha256=ref["streams"]["sha256"], common_frames=count)
        if row["streams"]["sha256"] == ref["streams"]["sha256"]:
            comp.update(lpips=0, lpips_by_frame=[0] * count, identical_mp4=True)
        else:
            comp.update(perceptual(path, ref_path, count))
        data["refs"][ref_key] = comp
        save(dst, data)
        print(
            key,
            "vs",
            ref_key,
            comp["psnr_db"],
            comp["lpips"],
            comp["pcm_cos"],
            flush=True,
        )


def speech(keys):
    import speech as a1speech
    from faster_whisper import WhisperModel
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from huggingface_hub import snapshot_download

    languages = {
        **a1speech.SCRIPT,
        "WOK": ("en", "Watch out—extra spicy, fresh off the flame!"),
    }
    path = snapshot_download(
        a1speech.MODEL,
        revision=a1speech.REVISION,
        allow_patterns=["*.bin", "*.json", "*.txt"],
    )
    model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=6)
    dst = HERE / "speech.json"
    data = (
        json.loads(dst.read_text())
        if dst.is_file()
        else {
            "model": a1speech.MODEL,
            "revision": a1speech.REVISION,
            "script": languages,
            "language_only": True,
            "vad": a1speech.VAD,
            "results": {},
        }
    )
    for key in keys:
        clip, row = verified(key)
        if not row["panel"] or row["scene"] not in languages:
            continue
        if data["results"].get(key, {}).get("sha256") == row["streams"]["sha256"]:
            continue
        lang, script = languages[row["scene"]]
        decoded = subprocess.check_output(
            [
                a1.FF,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(clip),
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
        pcm = np.frombuffer(decoded, "<f4")
        settings = {
            "language": lang,
            "beam_size": 5,
            "temperature": 0,
            "condition_on_previous_text": False,
            "word_timestamps": True,
        }
        raw, _ = model.transcribe(pcm, vad_filter=False, **settings)
        segments = list(raw)
        raw_text = "".join(seg.text for seg in segments).strip()
        regions = get_speech_timestamps(
            pcm, VadOptions(**a1speech.VAD, speech_pad_ms=0)
        )
        vad, _ = model.transcribe(
            pcm,
            vad_filter=True,
            vad_parameters=VadOptions(**a1speech.VAD, speech_pad_ms=200),
            **settings,
        )
        vad_text = "".join(seg.text for seg in vad).strip()
        data["results"][key] = {
            "sha256": row["streams"]["sha256"],
            "text": raw_text,
            "cer": a1speech.cer(script, raw_text),
            "vad_text": vad_text,
            "vad_cer": a1speech.cer(script, vad_text),
            "activity_s": [[r["start"] / 16000, r["end"] / 16000] for r in regions],
            "words": [
                [w.start, w.end, w.word, round(w.probability, 4)]
                for s in segments
                for w in s.words
            ],
        }
        save(dst, data)
        print(key, raw_text, "/", vad_text, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", action="store_true")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("keys", nargs="*")
    args = ap.parse_args()
    keys = args.keys or [p.stem for p in sorted(NATIVE.glob("*.mp4"))]
    if args.history:
        keys += [k for k in panel_keys(["A1M", "A1MD3"]) if clip_path(k).is_file()]
    if args.speech:
        speech(keys)
    else:
        for k in keys:
            score(k)
