"""Time-based review media. Never read a derivative to measure model quality."""

import json
import random
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from experiment import ROOT, job
from metrics import FF
from run import MEDIA, RAW, save

MASTERS = ROOT / "masters"
CLIPS = ROOT / "clips"
GRIDS = ROOT / "grids"
SHEETS = ROOT / "sheets"
REVIEW = ROOT / "review"
GRID = ("M", "MD3", "H4", "HS")
FIVE = (*GRID, "MW")
LABEL = {
    "M": "MAGI-2   /   BF16",
    "MD3": "MAGI-2   /   Mixed D3 S5",
    "H4": "H3   /   BF16",
    "HS": "H3   /   SubBlock + Cache",
    "MW": "MAGI-2   /   W4A4 S5",
}


def folder(path):
    path.mkdir(exist_ok=True)
    return path


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def encode(args, dst):
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run(
        [
            FF,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-filter_complex_threads",
            "2",
            "-filter_threads",
            "2",
            *args,
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(dst)


def render(j, *, proxy=True):
    """Separate, clearly identified 720p masters and small offline review proxies."""
    key = j["id"]
    src = MEDIA / (key + ".mp4")
    master = folder(MASTERS) / src.name
    small = folder(CLIPS) / src.name
    if master.exists() and (not proxy or small.exists()):
        return
    common = [
        "-threads",
        "2",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-af",
        "aresample=44100,apad",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-t",
        str(j["seconds"]),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-c:a",
        "aac",
    ]
    for dst, width, crf, audio, rate in [
        (master, 1280, 17, "192k", []),
        (small, 768, 22, "96k", ["-maxrate", "950k", "-bufsize", "1500k"]),
    ]:
        if dst.exists() or (dst == small and not proxy):
            continue
        # Frame-rate conversion by timestamp, not playback-rate change or optical interpolation.
        vf = f"scale={width}:{width * 9 // 16}:flags=lanczos,setsar=1,fps=25,tpad=stop_mode=clone:stop_duration=0.32"
        encode(common + ["-vf", vf, "-crf", str(crf), "-b:a", audio, *rate], dst)
    print("normalized", key, flush=True)


def grid(ids, sec, dest):
    """One synchronized video plus four selectable stereo tracks (default = first)."""
    overlay = Image.new("RGBA", (1920, 1080))
    draw = ImageDraw.Draw(overlay)
    args, graph = [], []
    for i, g in enumerate(GRID):
        args += ["-threads", "2", "-i", str(MASTERS / (ids[g] + ".mp4"))]
        graph.append(f"[{i}:v]scale=960:540:flags=lanczos,setsar=1[v{i}]")
        x, y = (i % 2) * 960, (i // 2) * 540
        draw.rectangle((x, y, x + 959, y + 38), (9, 19, 29, 218))
        draw.text((x + 17, y + 6), LABEL[g], font=font(21), fill="white")
        draw.text((x + 921, y + 7), str(i + 1), font=font(18), fill="#9ee5e4")
    graph.append("[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|960_0|0_540|960_540:shortest=1[quad]")
    graph.append("[quad][4:v]overlay=0:0:repeatlast=1[out]")
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "labels.png"
        overlay.save(image)
        args += ["-i", str(image), "-filter_complex", ";".join(graph), "-map", "[out]"]
        for i, g in enumerate(GRID):
            args += [
                "-map",
                f"{i}:a:0",
                f"-metadata:s:a:{i}",
                f"handler_name={LABEL[g]}",
                f"-disposition:a:{i}",
                "default" if i == 0 else "0",
            ]
        args += [
            "-t",
            str(sec),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-maxrate",
            "5000k",
            "-bufsize",
            "6000k",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ]
        encode(args, dest)
    assert dest.stat().st_size < 50_000_000


def frames(key, times):
    rec = json.loads((RAW / f"{key}.json").read_text())["streams"]["video"]
    fps = float(Fraction(rec["avg_frame_rate"]))
    needed = {min(int(t * fps + 0.5), int(rec["nb_frames"]) - 1): t for t in times}
    cap = cv2.VideoCapture(str(MEDIA / f"{key}.mp4"))
    result = {}
    for idx in range(max(needed) + 1):
        if not cap.grab():
            raise ValueError(f"missing frame {key}/{idx}")
        if idx in needed:
            ok, frame = cap.retrieve()
            assert ok
            result[needed[idx]] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return result


def contacts(ids, times, permutation, file, blind):
    w, h = (448, 252) if blind else (640, 360)
    line_height = 30
    sheet = Image.new("RGB", (w * len(times), (h + line_height) * len(permutation)), "#0f1a23")
    draw = ImageDraw.Draw(sheet)
    for row, g in enumerate(permutation):
        images = frames(ids[g], times)
        tag = "ABCDE"[row] if blind else LABEL[g]
        for col, t in enumerate(times):
            x, y = w * col, (h + line_height) * row
            draw.text((x + 10, y + 4), tag, fill="#9ee5e4", font=font(16))
            draw.text((x + w - 72, y + 4), f"{t:04.2f}s", fill="white", font=font(16))
            sheet.paste(images[t].resize((w, h), Image.Resampling.LANCZOS), (x, y + line_height))
    tmp = file.with_suffix(".part.png")
    sheet.save(tmp, compress_level=4)
    tmp.replace(file)


def panel(scene, sec):
    ids = {g: job(g, scene, sec)["id"] for g in FIVE}
    if not all((MASTERS / f"{key}.mp4").exists() for key in ids.values()):
        return False
    stem = f"{scene}_{sec}s"
    movie = folder(GRIDS) / (stem + ".mp4")
    contact = folder(SHEETS) / (stem + ".png")
    hidden = folder(REVIEW) / (stem + ".png")
    mapping = REVIEW / (stem + ".json")
    if not movie.exists():
        grid(ids, sec, movie)
    times = [0, 1, 2, 3, 4, 4.92] if sec == 5 else [0, 1, 3, 5, 7.5, 9.9]
    if not contact.exists():
        contacts(ids, times, FIVE, contact, False)
    if not mapping.exists():
        permutation = list(FIVE)
        random.SystemRandom().shuffle(permutation)
        save(mapping, dict(zip("ABCDE", permutation)))
    if not hidden.exists():
        contacts(ids, times, list(json.loads(mapping.read_text()).values()), hidden, True)
    return True


def review_slice(scene, sec, times, crop, filename):
    """Optional masked reinspection at extra timestamps or an exact spatial crop."""
    mapping = json.loads((REVIEW / f"{scene}_{sec}s.json").read_text())
    ids = {g: job(g, scene, sec)["id"] for g in FIVE}
    if not crop:
        contacts(ids, times, list(mapping.values()), filename, True)
        return
    w, h = 416, 234
    canvas = Image.new("RGB", (w * len(times), (h + 26) * 5), "#16232d")
    d = ImageDraw.Draw(canvas)
    for i, (tag, g) in enumerate(mapping.items()):
        for k, (t, im) in enumerate(frames(ids[g], times).items()):
            x, y = k * w, i * (h + 26)
            box = tuple(round(q * r) for q, r in zip(crop, (*im.size, *im.size)))
            d.text((x + 8, y + 3), f"{tag}    {t:.2f}s", fill="white", font=font(16))
            canvas.paste(im.crop(box).resize((w, h), Image.Resampling.LANCZOS), (x, y + 26))
    canvas.save(filename)
