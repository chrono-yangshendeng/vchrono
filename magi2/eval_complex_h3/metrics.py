"""CPU only. Score decoded native MP4s, never the scaled review videos."""

import argparse
import json
import os
import re
import shutil
import subprocess
from fractions import Fraction

import cv2
import numpy as np
from scipy.signal import find_peaks

from experiment import CASES, ROOT, digest, job, plan
from run import BIN, MEDIA, RAW, complete, save

OUT = ROOT / "scores"
LIMITS = json.loads((ROOT / "gate.json").read_text())["review_if"]
cv2.setNumThreads(1)
FF = os.environ.get("FFMPEG") or (
    str(BIN / "ffmpeg") if (BIN / "ffmpeg").exists() else shutil.which("ffmpeg")
)
if not FF:
    import imageio_ffmpeg

    FF = imageio_ffmpeg.get_ffmpeg_exe()


def finite(value):
    return round(float(value), 6) if np.isfinite(value) else None


def cosine(a, b):
    a, b = a.ravel().astype("float64"), b.ravel().astype("float64")
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return finite(np.dot(a, b) / norm) if norm > 1e-12 else None


def db(power):
    return finite(10 * np.log10(max(float(power), 1e-12)))


def pcm(path):
    buf = subprocess.check_output(
        [
            FF,
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-f",
            "f32le",
            "-",
        ]
    )
    samples = np.frombuffer(buf, "<f4").reshape(-1, 2)
    assert np.isfinite(samples).all() and len(samples) > 44100
    return samples


def spectrum(samples):
    # 40 ms per window, 10 ms hop; retain both channels for the cosine.
    windows = np.lib.stride_tricks.sliding_window_view(samples, 1764, axis=0)[::441]
    return np.abs(np.fft.rfft(windows * np.hanning(1764).astype("float32"), axis=-1)).astype("float32")


def audio_profile(samples):
    mag = spectrum(samples).mean(axis=1)
    energy = np.mean(samples**2)
    frames = samples[: len(samples) // 882 * 882].reshape(-1, 882, 2)
    flux = np.sqrt(np.sum(np.maximum(0, np.diff(np.log1p(5 * mag), axis=0)) ** 2, axis=1))
    floor = np.median(flux)
    mad = np.median(np.abs(flux - floor))
    peaks, _ = find_peaks(flux, height=max(0.1, floor + 3 * mad), distance=13, prominence=max(0.1, 2 * mad))
    return {
        "rms_dbfs": db(energy),
        "peak_dbfs": db(np.max(samples**2)),
        "quiet_pct": finite(100 * np.mean(np.mean(frames**2, axis=(1, 2)) < 1e-5)),
        "onsets_s": [round((int(i) + 3) / 100, 2) for i in peaks],
    }


def anchor_ssim(a, b):
    x, y = (np.asarray(z, np.float32) for z in (a, b))

    def blur(f):
        return cv2.GaussianBlur(f, (11, 11), 1.5)

    u, v = blur(x), blur(y)
    c1, c2 = 2.55**2, 7.65**2
    s = (2 * u * v + c1) * (2 * (blur(x * y) - u * v) + c2)
    denom = (u * u + v * v + c1) * (blur(x * x) + blur(y * y) - u * u - v * v + c2)
    return finite(np.mean((s / denom)[5:-5, 5:-5]))


def motion(path, ref_path, v):
    cap = cv2.VideoCapture(str(path))
    fps = float(Fraction(v["avg_frame_rate"]))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.001
    prev = None
    flow_s, pan_s, support, sharpness, delta, residual, track = [], [], [], [], [], [], []
    ref_ssim = None
    w, h = 384, 216
    x, y = np.meshgrid(np.arange(w, dtype="float32"), np.arange(h, dtype="float32"))
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]])
    for i in range(int(v["nb_read_frames"])):
        ok, bgr = cap.read()
        assert ok, (path, i)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if i == 0 and ref_path:
            ref = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
            ref_ssim = anchor_ssim(cv2.resize(ref, gray.shape[::-1], interpolation=cv2.INTER_CUBIC), gray)
        # Common spatial support, native frame cadence. No synthetic motion.
        mid = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
        sharpness.append(cv2.Laplacian(mid, cv2.CV_32F).var())
        frame = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, frame, None, 0.5, 4, 21, 4, 7, 1.5, 0)
            fx, fy = flow[..., 0], flow[..., 1]
            flow_s.append(np.mean(np.hypot(fx, fy)) * fps * 1280 / w)
            delta.append(cv2.absdiff(frame, prev).mean())
            rx, ry = x + fx, y + fy
            region = (rx >= 0) & (rx < w - 1) & (ry >= 0) & (ry < h - 1)
            warp = cv2.remap(frame, rx, ry, cv2.INTER_LINEAR)
            residual.append(cv2.absdiff(prev, warp)[region].mean())
            # Independent sparse fit estimates coherent whole-view travel, not camera pose.
            pts = cv2.goodFeaturesToTrack(prev, 300, 0.01, 6)
            speed, ratio = None, 0
            if pts is not None and len(pts) >= 12:
                dest, valid, _ = cv2.calcOpticalFlowPyrLK(prev, frame, pts, None)
                good = valid.ravel() == 1
                if good.sum() >= 12:
                    fit, mask = cv2.estimateAffinePartial2D(
                        pts[good], dest[good], method=cv2.RANSAC, ransacReprojThreshold=2.5
                    )
                    if fit is not None:
                        ratio = mask.mean()
                        if ratio >= 0.4:
                            moved = corners @ fit[:, :2].T + fit[:, 2]
                            speed = np.linalg.norm(moved - corners, axis=1).mean() * fps * 1280 / w
                            pan_s.append(speed)
            support.append(ratio)
            track.append(
                [
                    round(i / fps, 4),
                    finite(flow_s[-1]),
                    finite(speed) if speed is not None else None,
                    finite(delta[-1]),
                    finite(residual[-1]),
                ]
            )
        prev = frame
    cap.release()
    # Residual threshold is fixed, not adapted to the clip. Occlusions also fire it.
    residual = np.asarray(residual)
    energy = np.asarray(delta)
    changes = np.abs(np.diff(energy, prepend=energy[0]))
    peaks, _ = find_peaks(changes, distance=round(0.13 * fps), prominence=max(1.0, np.median(changes) * 2))
    return {
        "mean_flow_px_s": finite(np.mean(flow_s)),
        "p90_flow_px_s": finite(np.percentile(flow_s, 90)),
        "affine_px_s": finite(np.median(pan_s)) if pan_s else None,
        "affine_valid_pct": finite(100 * len(pan_s) / len(support)),
        "lap_var": finite(np.median(sharpness)),
        "mean_abs_delta": finite(energy.mean()),
        "compensated_mae": finite(residual.mean()),
        "flicker_pct": finite(100 * np.mean(residual > 10)),
        "near_static_pct": finite(100 * np.mean(energy < 1)),
        "first_ssim": ref_ssim,
        "visual_peaks_s": [round((int(i) + 1) / fps, 3) for i in peaks],
        "trace_columns": ["s", "flow_px_s", "affine_px_s", "delta", "compensated_mae"],
        "trace": track,
    }


def cues(j, v, a):
    # Proposals only. Peaks need not be the semantic event; no lip-sync claims.
    def match(peaks, t):
        near = min(peaks, key=lambda x: abs(x - t), default=None)
        if near is not None and abs(near - t) <= 0.25:
            peaks.remove(near)
            return near

    sounds, moves = list(a["onsets_s"]), list(v["visual_peaks_s"])
    items = []
    for e in CASES[j["scene"], j["seconds"]]["events"]:
        t = e["s"]
        s, m = match(sounds, t), match(moves, t)
        items.append(
            {
                "target_s": t,
                "sound_s": s,
                "motion_s": m,
                "audio_minus_motion_ms": round(1000 * (s - m)) if s is not None and m is not None else None,
            }
        )
    return items


def compare(path, ref, samples, native):
    # FFmpeg SSIM/PSNR use all common YUV frames. Only the preview needs resizing.
    base = "" if native else "scale=1280:720:flags=bicubic,fps=25,"
    graph = f"[0:v]{base}split=2[x][a];[1:v]split=2[y][b];[x][y]ssim=shortest=1;[a][b]psnr=shortest=1"
    run = subprocess.run(
        [
            FF,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-threads",
            "2",
            "-i",
            str(path),
            "-threads",
            "2",
            "-i",
            str(ref),
            "-filter_complex_threads",
            "2",
            "-lavfi",
            graph,
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    def value(pattern):
        val = re.search(pattern, run.stderr)
        if val is None:
            raise ValueError(run.stderr[-700:])
        return finite(float(val[1]))

    other = pcm(ref)
    n = min(len(samples), len(other))
    x, y = samples[:n], other[:n]
    return {
        "reference": ref.stem,
        "native": native,
        "audio_samples": n,
        "psnr_db": value(r"average:([0-9.]+|inf)"),
        "ssim": value(r"All:([0-9.]+)"),
        "pcm_cos": cosine(x, y),
        "stft_cos": cosine(spectrum(x), spectrum(y)),
        "snr_db": finite(db(np.mean(y**2)) - db(np.mean((x - y) ** 2))),
    }


def flags(j, score, ref):
    p, v, v0 = score["relative"], score["video"], ref["video"]
    if score["audio"]["rms_dbfs"] < -55:
        return ["silent"]
    triggers = []
    for key in ("psnr_db", "ssim", "stft_cos"):
        if p[key] is None or p[key] < LIMITS[key + "_below"]:
            triggers.append(key)
    if v["flicker_pct"] - v0["flicker_pct"] > LIMITS["flicker_increase_pp_above"]:
        triggers.append("flicker")
    lo, hi = LIMITS["motion_ratio_outside"]
    if not lo * v0["mean_flow_px_s"] <= v["mean_flow_px_s"] <= hi * v0["mean_flow_px_s"]:
        triggers.append("motion")
    if j["image"] and v0["first_ssim"] - v["first_ssim"] > LIMITS["first_frame_ssim_drop_above"]:
        triggers.append("anchor")
    if j["scene"] in ("P09", "P10") and p["snr_db"] < LIMITS["dialogue_snr_db_below"]:
        triggers.append("speech_snr")
    return triggers


def score(j):
    f = OUT / (j["id"] + ".json")
    if not (RAW / f.name).exists():
        return
    r = json.loads((RAW / f.name).read_text())
    s = json.loads(f.read_text()) if f.is_file() else {}
    if s.get("sha256") != r["streams"]["sha256"]:
        s = {}
    path = MEDIA / (j["id"] + ".mp4")
    samples = None
    if not s:
        assert complete(j)
        samples = pcm(path)
        audio = audio_profile(samples)
        video = motion(path, ROOT / j["image"] if j["image"] else None, r["streams"]["video"])
        s = {
            "id": j["id"],
            "sha256": digest(path.read_bytes()),
            "audio": audio,
            "video": video,
            "cue_candidates": cues(j, video, audio),
            "relative": None,
            "review": None,
        }
        save(f, s)
        print("scored", j["id"], flush=True)
    base = "M" if j["model"] == "magi" else "H4"
    if j["group"] in (base, "H1", "H2"):
        return
    size = j["requested_short_edge"]
    other = job(base, j["scene"], j["seconds"], 720 if size == 540 else size)
    refscore = OUT / (other["id"] + ".json")
    if not refscore.exists():
        return
    ref = json.loads(refscore.read_text())
    if s.get("reference_sha256") == ref["sha256"] and s.get("relative"):
        return
    assert complete(other)
    s["relative"] = compare(
        path, MEDIA / (other["id"] + ".mp4"), pcm(path) if samples is None else samples, size != 540
    )
    s["reference_sha256"] = ref["sha256"]
    s["review"] = flags(j, s, ref) if size != 540 else ["different_grid"]
    save(f, s)
    print("paired", j["id"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for j in sorted(plan(), key=lambda j: j["group"] not in ("M", "H4")):
        if not args.ids or j["id"] in args.ids:
            score(j)
