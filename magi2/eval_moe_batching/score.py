"""Offline, native-resolution paired scores. No quality metric uses the comparison encode."""

import csv
import itertools
import json
import os
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from check_env import HERE, save, sha
from run import ORDER, SCENES, job, load, quality

FF = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
PROBE = os.environ.get("FFPROBE", "ffprobe")
RAW = HERE / "raw"
MEDIA = HERE / "media"
cv2.setNumThreads(1)


def cos(x, y):
    x, y = x.ravel().astype(np.float64), y.ravel().astype(np.float64)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if not denom:
        raise ValueError("Cosine undefined for silent audio")
    return float(np.clip(np.dot(x, y) / denom, -1, 1))


def pcm(path):
    return np.frombuffer(
        subprocess.check_output(
            [
                FF,
                "-nostdin",
                "-v",
                "error",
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
        ),
        "<f4",
    ).reshape(-1, 2)


def spec(x):
    windows = np.lib.stride_tricks.sliding_window_view(x, 1764, axis=0)[::441]
    return np.abs(np.fft.rfft(windows * np.hanning(1764).astype("float32"), axis=-1))


def latent(a, b, modality):
    with np.load(a) as left, np.load(b) as right:
        x, y = left[modality], right[modality]
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    err = y.astype(np.float64) - x
    if modality == "video":
        err = err.reshape(len(err), -1).T
    l1 = np.linalg.norm(err, ord=1, axis=1)
    l2 = np.linalg.norm(err, ord=2, axis=1)
    return {
        "shape": list(x.shape),
        "bit_equal": x.tobytes() == y.tobytes(),
        "l1_max": float(l1.max()),
        "l1_mean": float(l1.mean()),
        "l2_max": float(l2.max()),
        "l2_mean": float(l2.mean()),
        "max_abs": float(np.abs(err).max()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "relative_l2": float(np.linalg.norm(err) / np.linalg.norm(x.astype(np.float64))),
    }


@cache
def network():
    import lpips

    torch.set_num_threads(6)
    return lpips.LPIPS(net="alex", version="0.1", verbose=False).cpu().eval()


def decode(paths):
    sources = [cv2.VideoCapture(str(p)) for p in paths]
    try:
        while True:
            data = [s.read() for s in sources]
            if not any(ok for ok, _ in data):
                return
            assert all(ok for ok, _ in data)
            yield [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for _, frame in data]
    finally:
        for s in sources:
            s.release()


@torch.inference_mode()
def perceptual(a, b):
    model = network()
    distances = []
    frames = decode([a, b])
    while batch := list(itertools.islice(frames, 4)):
        pairs = [
            torch.from_numpy(np.stack(part)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
            for part in zip(*batch)
        ]
        distances.extend(model(*pairs).flatten().tolist())
    assert distances and np.isfinite(distances).all()
    return distances


def compare(a, b):
    graph = "[0:v]split[x][y];[1:v]split[u][v];[x][u]ssim=shortest=1;[y][v]psnr=shortest=1"
    text = subprocess.run(
        [
            FF,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-threads",
            "2",
            "-i",
            str(a),
            "-threads",
            "2",
            "-i",
            str(b),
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
    ).stderr
    psnr = re.search(r"average:([0-9.]+|inf)", text)[1]
    ssim = float(re.search(r"All:([0-9.]+)", text)[1])
    x, y = pcm(a), pcm(b)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    lps = perceptual(a, b)
    return {
        "reference_sha256": sha(a),
        "candidate_sha256": sha(b),
        "frames": len(lps),
        "psnr_db": "inf" if psnr == "inf" else float(psnr),
        "ssim": ssim,
        "lpips": float(np.mean(lps)),
        "lpips_by_frame": lps,
        "pcm_samples": n,
        "pcm_cos": cos(x, y),
        "stft_cos": cos(spec(x), spec(y)),
    }


def verified(folder, ident):
    p = folder / f"{ident}.mp4"
    meta = load(folder / "streams.json")[ident]
    assert sha(p) == meta["sha256"]
    begin = load(folder / "begin.json")
    (desc,) = [d for d in begin["requests"] if d["scene"] == ident]
    return p, desc, int(meta["video"]["nb_read_frames"])


def contrast(ident, a, b, relation):
    left, target, count = verified(a, ident)
    right, other, frames = verified(b, ident)
    assert target == other and count == frames
    data = compare(left, right)
    assert data["frames"] == count
    data.update(scene=ident, request=target, relation=relation, left=a.name, right=b.name)
    for m in ("video", "audio"):
        data[m] = latent(left.with_suffix(".npz"), right.with_suffix(".npz"), m)
    if relation == "neighbor":
        neighbor = "P01"
        pa, first, _ = verified(a, neighbor)
        pb, second, _ = verified(b, neighbor)
        assert first["seed"] != second["seed"] and sha(pa) != sha(pb)
        data["neighbor_seeds"] = [first["seed"], second["seed"]]
    print(ident, relation, b.name, data["video"]["max_abs"], data["lpips"], flush=True)
    return data


def heading(columns, w, h=48):
    img = Image.new("RGB", (w * len(columns), h), "#0d213a")
    pen = ImageDraw.Draw(img)
    for j, title in enumerate(columns):
        pen.text(
            (j * w + 18, h // 2), title, fill="#def3ff", font=ImageFont.load_default(size=24), anchor="lm"
        )
    return np.asarray(img)


def montage(ident, paths, labels, stable):
    width, height, fr = 896, 512, 12.5
    recipe = "FA4 Mixed " + ("fixed tiles" if stable else "fast")
    title = heading([f"{ident}     /     {label}     /     {recipe}" for label in labels], width)
    sheet, frames = [], 0
    basename = f"{ident}_stable" if stable else ident
    png = MEDIA / f"{basename}.png"
    video = MEDIA / f"{basename}.mp4"
    render = len(labels) == 3
    args = [
        FF,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width * len(paths)}x{height + len(title)}",
        "-framerate",
        "25/2",
        "-i",
        "-",
    ]
    for p in paths:
        args += ["-i", str(p)]
    args += ["-map", "0:v", "-c:v", "libx264", "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p"]
    for i, label in enumerate(labels):
        args += [
            "-map",
            f"{i + 1}:a:0",
            f"-metadata:s:a:{i}",
            f"handler_name={ident} {label}",
            f"-disposition:a:{i}",
            "default" if i == 0 else "0",
        ]
    args += ["-c:a", "copy", "-movflags", "+faststart", str(video)]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE) if render else None
    try:
        for i, row in enumerate(decode(paths)):
            assert all(x.shape == (height, width, 3) for x in row)
            full = np.hstack(row)
            if proc:
                proc.stdin.write(np.vstack([title, full]).tobytes())
            if i in (14, 61, 105):
                stamp = heading([f"{ident}   /   {label}    +{i / fr:.2f} s" for label in labels], width)
                sheet.extend([stamp, full])
            frames += 1
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Comparison encode failed")
    assert frames == 125 and len(sheet) == 6
    Image.fromarray(np.vstack(sheet)).save(png, optimize=True)
    result = {"scene": ident, "labels": labels, "png": sha(png), "indices": [14, 61, 105]}
    if render:
        info = json.loads(
            subprocess.check_output(
                [
                    PROBE,
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_entries",
                    "stream=codec_type,codec_name,width,height,duration,nb_read_frames,channels,sample_rate",
                    "-of",
                    "json",
                    str(video),
                ]
            )
        )["streams"]
        assert (
            len(info) == 4 and info[0]["codec_type"] == "video" and int(info[0]["nb_read_frames"]) == 125
        )
        assert all(s["codec_type"] == "audio" and s["channels"] == 2 for s in info[1:])
        for i, p in enumerate(paths):

            def packet_hash(path, idx):
                return subprocess.check_output(
                    [
                        FF,
                        "-nostdin",
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-map",
                        f"0:a:{idx}",
                        "-c:a",
                        "copy",
                        "-f",
                        "hash",
                        "-hash",
                        "sha256",
                        "-",
                    ]
                ).strip()

            assert packet_hash(p, 0) == packet_hash(video, i)
        result.update(mp4=sha(video), streams=info)
    return result


def equivalence(stable=False):
    MEDIA.mkdir(exist_ok=True)
    scores = []
    media = []
    unavailable = []
    prefix = "stable_quality" if stable else "quality"
    for i, ident in enumerate(ORDER[:4]):
        solo = (
            RAW
            / job("mixed", SCENES[0], 1, kind="solo", prompts=[ident], suffix="_" + ident, stable=stable)[
                "id"
            ]
        )
        paths, labels = [solo / f"{ident}.mp4"], ["B=1"]
        for b in (2, 4):
            if i >= b:
                continue
            packed = RAW / job("mixed", SCENES[0], b, kind="packed", stable=stable)["id"]
            scores.append(contrast(ident, solo, packed, "solo"))
            paths.append(packed / f"{ident}.mp4")
            labels.append(f"B={b}")
        media.append(montage(ident, paths, labels, stable))
    for case in quality(stable):
        if case["kind"] != "perturb":
            continue
        changed = RAW / case["id"]
        base = RAW / case["id"].replace("perturb_", "packed_")
        if not (changed / "complete.json").exists():
            unavailable.append(case["id"])
            continue
        scores.append(contrast("P02", base, changed, "neighbor"))
    save(HERE / f"{prefix}.json", {"scores": scores, "media": media, "unavailable": unavailable})
    export_csv(prefix, scores)


def export_csv(prefix, scores):
    records = []
    for x in scores:
        d = {k: v for k, v in x.items() if not isinstance(v, (list, dict))}
        for name in ("video", "audio"):
            d.update({f"{name}_{k}": v for k, v in x[name].items() if k != "shape"})
        records.append(d)
    with (HERE / f"{prefix}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def reference_distances(root):
    """Compare measured warm P02 outputs with the same prompt + seed in Track A."""
    index = HERE / "serving_quality.json"
    data = load(index) if index.exists() else {}
    with (HERE.parent / "eval_complex_h3/measurements.csv").open() as f:
        hashes = {row["id"]: row["file_sha256"] for row in csv.DictReader(f)}
    for p in sorted(RAW.glob("test_*_720p*_b*_r1/P02.mp4")):
        clip, target, frames = verified(p.parent, "P02")
        begin = load(p.parent / "begin.json")
        case = begin["job"]
        ref = f"M_P02_{case['seconds']}s_720"
        anchor = root / f"{ref}.mp4" if root.is_dir() else Path(str(root) + f"{ref}.mp4")
        meta = load(HERE.parent / "eval_complex_h3/raw" / f"{ref}.json")
        assert sha(anchor) == hashes[ref]
        assert meta["seed"] == target["seed"] and meta["prompt_sha256"] == target["sha256"]
        key = p.parent.name
        if key in data and data[key]["candidate_sha256"] == sha(clip):
            continue
        entry = compare(anchor, clip)
        assert entry["frames"] == frames
        data[key] = dict(entry, reference=ref)
        save(index, data)
        print(key, entry["lpips"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--stable", action="store_true")
    options = parser.parse_args()
    if options.reference:
        reference_distances(options.reference)
    else:
        equivalence(options.stable)
