"""Frame-accurate contact sheets, masked review sheets and independently selectable AAC."""

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

import av
import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from corpus import LABEL, clip_path, key, verified
from measure import CONFIG, HERE, save, sha

FF = imageio_ffmpeg.get_ffmpeg_exe()
TIMES = {
    "P02": [0.12, 0.38, 0.63, 0.91],
    "P03": [0.06, 0.36, 0.62, 0.94],
    "P04": [0.14, 0.43, 0.60, 0.87],
    "P05": [0.18, 0.41, 0.62, 0.89],
    "P07": [0.14, 0.50, 0.72, 0.93],
    "P08": [0.12, 0.32, 0.52, 0.78],
    "P09": [0.13, 0.29, 0.47, 0.89],
    "P10": [0.14, 0.30, 0.49, 0.72],
    "WOK": [0.22, 0.49, 0.69, 0.81],
}
ORDER = ["D", "H", "P", "S4B", "O", "ON"]
LONG_ORDER = ["D", "H", "P15", "S", "SF", "SU"]
BG, FG, TEAL = "#0f2334", "#ffffff", "#92eadc"


def font(n):
    for candidate in ("Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, n)
        except OSError:
            pass
    return ImageFont.load_default(n)


def frame_numbers(scene, sec):
    return [round(t * sec * 25) for t in TIMES[scene]]


def frames(path, numbers):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 25
    result = []
    for i in range(max(numbers) + 1):
        assert cap.grab(), (path, i)
        if i in numbers:
            ok, bgr = cap.retrieve()
            assert ok
            result.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    assert len(result) == len(numbers)
    return result


def contact(scene, sec, clips, path, masked, numbers=None):
    w, h, bar = 576, 324, 34
    gutter = 0 if masked else 6
    numbers = frame_numbers(scene, sec) if numbers is None else numbers
    assert numbers == sorted(set(numbers)) and all(0 <= i < sec * 25 for i in numbers)
    sheet = Image.new(
        "RGB", ((w + gutter) * len(numbers) - gutter, (h + bar) * len(clips)), BG
    )
    draw = ImageDraw.Draw(sheet)
    for r, (g, p) in enumerate(clips):
        tag = chr(65 + r) if masked else LABEL[g]
        for col, (idx, frame) in enumerate(
            zip(numbers, frames(p, numbers), strict=True)
        ):
            x, y = (w + gutter) * col, (h + bar) * r
            draw.text((x + 12, y + 6), tag, fill=TEAL, font=font(19))
            draw.text(
                (x + w - 12, y + 6),
                f"{scene}    {idx / 25:.2f} s    f{idx}",
                anchor="ra",
                fill=FG,
                font=font(17),
            )
            sheet.paste(frame.resize((w, h), Image.Resampling.LANCZOS), (x, y + bar))
    path.parent.mkdir(exist_ok=True)
    sheet.save(path, compress_level=4)
    assert path.stat().st_size < 20 * 2**20


def encode(cmd, path):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part.mp4")
    subprocess.run(
        [
            FF,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-filter_complex_threads",
            "3",
            "-filter_threads",
            "2",
            *cmd,
            "-threads:v",
            "5",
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
    tmp.replace(path)


def quad(clips, sec, dst):
    assert len(clips) == 4
    canvas = Image.new("RGBA", (1920, 1080))
    draw = ImageDraw.Draw(canvas)
    args, filters = [], []
    for i, (g, p) in enumerate(clips):
        args.extend(["-threads", "2", "-i", str(p)])
        filters.append(
            f"[{i}:v]setpts=PTS-STARTPTS,scale=896:504:flags=lanczos,setsar=1,"
            f"pad=960:540:32:36:color={BG.replace('#', '0x')}[v{i}]"
        )
        x, y = (i % 2) * 960, (i // 2) * 540
        draw.text((x + 32, y + 6), LABEL[g], fill=FG, font=font(21))
        draw.text(
            (x + 925, y + 7), f"AUDIO {i + 1}", fill=TEAL, font=font(18), anchor="ra"
        )
    filters += [
        "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|960_0|0_540|960_540:shortest=1[q]",
        "[q][4:v]overlay=0:0:repeatlast=1[out]",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        label = Path(tmp) / "title.png"
        canvas.save(label)
        args += [
            "-i",
            str(label),
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
        ]
        for i, (g, _) in enumerate(clips):
            args += [
                "-map",
                f"{i}:a:0",
                f"-metadata:s:a:{i}",
                f"handler_name={LABEL[g]}",
                f"-disposition:a:{i}",
                "default" if i == 0 else "0",
            ]
        encode(
            [
                *args,
                "-t",
                str(sec),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "19",
                "-maxrate",
                "11M",
                "-bufsize",
                "12M",
                "-c:a",
                "copy",
            ],
            dst,
        )
    with av.open(str(dst)) as f:
        assert len(f.streams.audio) == 4 and f.streams.video[0].frames == 25 * sec
        assert all(
            s.codec_context.sample_rate == 44100
            and s.codec_context.channels == 2
            and s.codec_context.name == "aac"
            for s in f.streams.audio
        )
        assert all(
            s.metadata["handler_name"] == LABEL[g]
            for s, (g, _) in zip(f.streams.audio, clips, strict=True)
        )
    assert dst.stat().st_size < 50_000_000


def preview(p, dst, sec, force):
    if force or not dst.exists():
        encode(
            [
                "-i",
                str(p),
                "-t",
                str(sec),
                "-vf",
                "scale=512:288:flags=lanczos",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "25",
                "-maxrate",
                "540k" if sec == 15 else "700k",
                "-bufsize",
                "1100k",
                "-g",
                "25",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
            ],
            dst,
        )


def render(scene, sec, masked, force):
    slug = f"{scene}_{sec}s"
    if sec == 15:
        assert scene == "P02" and not masked
        groups = LONG_ORDER
    elif masked:
        groups = ["D", "H", "P", "A1MD3"]
    else:
        groups = ORDER
    paths = {g: verified(key(g, scene, sec))[0] for g in groups}
    times = frame_numbers(scene, sec)
    if masked:
        review = HERE / "review"
        record = review / (slug + ".json")
        if record.exists():
            order = json.loads(record.read_text())
            assert set(order) == set(groups), "Do not relabel a reviewed set"
        else:
            order = groups.copy()
            random.SystemRandom().shuffle(order)
            save(record, order)
        contact(
            scene, sec, [(g, paths[g]) for g in order], review / (slug + ".png"), True
        )
        return None
    clips = list(paths.items())
    page = HERE / "sheets" / (slug + ".png")
    if force or not page.exists():
        contact(scene, sec, clips, page, False)
    # Do not substitute historic clips for missing same-machine observations.
    extra = ("R4B", "R4B_repeat", "S4B") if sec == 15 else ("S", "SF", "SU", "R4B")
    for g in extra:
        if clip_path(key(g, scene, sec)).is_file():
            paths[g] = verified(key(g, scene, sec))[0]
    for g, p in paths.items():
        preview(p, HERE / "clips" / (key(g, scene, sec) + ".mp4"), sec, force)
    entry = {
        "scene": scene,
        "seconds": sec,
        "rows": list(paths),
        "sheet_rows": groups,
        "keyframes": times,
        "sheet_sha256": sha(page.read_bytes()),
        "quads": [],
    }
    if sec == 15:
        # This separate case is never pooled into the 12 paired inputs.
        combinations = [
            ("", ["D", "H", "P15", "SF"], "八卡宽表与 D3 + S5"),
            (
                "_four",
                ["D", "R4B", "R4B_repeat", "S4B" if "S4B" in paths else "H"],
                "四卡 FP8 首条与复测",
            ),
        ]
    else:
        combinations = [
            ("", groups[:4], "RBA 与四卡 Mixed"),
            ("_omni", ["D", "P", "O", "ON"], "RBA 与 Omni BF16 / NVFP4"),
            ("_sg", ["S", "SF", "SU", "S4B"], "SGLang 四档"),
        ]
    for suffix, order, title in combinations:
        path = HERE / "grids" / (slug + suffix + ".mp4")
        if force or not path.exists():
            quad([(g, paths[g]) for g in order], sec, path)
        entry["quads"].append(
            {
                "name": path.name,
                "title": title,
                "order": order,
                "sha256": sha(path.read_bytes()),
                "bytes": path.stat().st_size,
            }
        )
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only")
    args = parser.parse_args()
    report = []
    inputs = list(CONFIG["panel"])
    if not args.masked and clip_path(key("R4B_repeat", "P02", 15)).is_file():
        inputs.append(("P02", 15))
    for s, t in inputs:
        if args.only and args.only != f"{s}_{t}s":
            continue
        report.append(render(s, t, args.masked, args.force))
        print(s, t, flush=True)
    if not args.masked and not args.only:
        save(HERE / "media.json", report)
