"""Focused audits on originals: fast speech, fire and ticket text, and the P08 tones."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import find_peaks

from corpus import LABEL, clip_path, key, verified
from measure import HERE, save, sha
from media import BG, TEAL, font, frames
from quality import a1

GROUPS = ["D", "H", "P", "S4B", "O", "ON", "A1MD3"]
DETAILS = {
    "sol": [
        ("P02", 5, 48, 295, 288),
        ("P05", 5, 78, 420, 290),
        ("P10", 5, 61, 180, 180),
        ("WOK", 10, 55, 255, 275),
    ],
    "particles": [
        ("P05", 5, 78, 420, 290),
        ("P05", 10, 102, 260, 220),
        ("WOK", 10, 55, 255, 275),
        ("WOK", 10, 201, 290, 65),
    ],
    "speech": [
        ("P09", 5, 36, 88, 175),
        ("P10", 5, 61, 180, 180),
        ("P10", 5, 90, 510, 240),
        ("P10", 10, 123, 52, 124),
    ],
    "detail": [
        ("P07", 5, 116, 350, 135),
        ("P08", 5, 65, 130, 165),
        ("P02", 5, 48, 295, 288),
        ("P04", 5, 109, 590, 325),
    ],
}


def crops(name, samples):
    groups = ["D", "H", "P", "S", "SF", "SU", "S4B"] if name == "sol" else GROUPS
    available = [
        g
        for g in groups
        if all(clip_path(key(g, s, t)).is_file() for s, t, *_ in samples)
    ]
    w, h, gap, title = 600, 348, 6, 32
    sheet = Image.new("RGB", (4 * (w + gap) - gap, len(available) * (h + title)), BG)
    draw = ImageDraw.Draw(sheet)
    for row, g in enumerate(available):
        for i, (s, t, idx, x, y) in enumerate(samples):
            p, _ = verified(key(g, s, t))
            (image,) = frames(p, [idx])
            assert x + w <= image.width and y + h <= image.height
            col, line = i * (w + gap), row * (h + title)
            draw.text((col + 10, line + 4), LABEL[g], fill=TEAL, font=font(18))
            draw.text(
                (col + w - 9, line + 4),
                f"{s} / {t}s    f{idx}    {idx / 25:.2f}s",
                fill="white",
                font=font(17),
                anchor="ra",
            )
            sheet.paste(image.crop((x, y, x + w, y + h)), (col, line + title))
    dest = HERE / "sheets" / (name + ".png")
    sheet.save(dest, compress_level=4)
    assert dest.stat().st_size < 20 * 2**20
    return {
        "rows": available,
        "scene_sec_frame_left_top": samples,
        "sha256": sha(dest.read_bytes()),
    }


def piano():
    result = {}
    for g in GROUPS:
        k = key(g, "P08", 5)
        if not clip_path(k).exists():
            continue
        samples = a1.pcm(verified(k)[0]).mean(axis=1)
        peaks = []
        for cue in a1.CASES["P08", 5]["events"]:
            t = cue["s"]
            wave = samples[round((t + 0.02) * 44100) : round((t + 0.38) * 44100)]
            amps = np.abs(np.fft.rfft(wave * np.hanning(wave.size), 44100))
            bins, _ = find_peaks(amps, distance=10)
            strongest = sorted(
                (i for i in bins if 160 <= i <= 900), key=lambda i: -amps[i]
            )[:4]
            peaks.append({"target": t, "peaks_hz": [int(i) for i in strongest]})
        result[g] = peaks
    return result


if __name__ == "__main__":
    save(
        HERE / "details.json",
        {
            "crops": {k: crops(k, v) for k, v in DETAILS.items()},
            "piano": piano(),
            "note": "600x348 native crops. P08: 20-380ms after each target, Hann, 160-900Hz peaks; not pitch labels.",
        },
    )
