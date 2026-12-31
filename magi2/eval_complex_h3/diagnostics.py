"""Post-unmasking checks on native MP4s. These do not change the frozen ratings or gate."""

import itertools
from fractions import Fraction

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.signal import find_peaks

from compose import LABEL, SHEETS, folder, font, frames
from data import load, write
from experiment import CASES, EDGE, MAIN, ROOT, digest
from metrics import MEDIA, RAW, compare, pcm

# Within SGLang, change one setting per pair. These are *not* the primary
# scores against Omni BF16. In particular, MW vs MD3 changes two settings.
PAIRS = [
    ("MN", "MS", "FA, Mixed: cache off -> S5"),
    ("MS", "MW", "FA, S5: Mixed -> W4A4"),
    ("MS", "MD3", "Mixed, S5: FA -> Sol D3"),
    ("MD3", "MD2", "Mixed, S5: D3 -> D2"),
    ("MD3", "MD4", "Mixed, S5: D3 -> D4"),
    ("MD3", "MD3S4", "Mixed, D3: S5 -> S4"),
    ("MD3", "MD3S6", "Mixed, D3: S5 -> S6"),
]


def native(key):
    path = MEDIA / (key + ".mp4")
    record = load(RAW / (key + ".json"))
    assert record["streams"]["sha256"] == digest(path.read_bytes())
    return record, path


def ablate(scene, source, target, change):
    base, ref = native(f"{source}_{scene}_10s_720")
    new, path = native(f"{target}_{scene}_10s_720")
    for k in ("prompt_sha256", "image_sha256", "seed", "seconds", "requested_short_edge"):
        assert new[k] == base[k]
    assert new["config"]["engine"] == base["config"]["engine"] == "sglang"
    for k in ("avg_frame_rate", "width", "height", "nb_read_frames"):
        assert new["streams"]["video"][k] == base["streams"]["video"][k]
    return {
        "change": change,
        "id": new["id"],
        "reference_sha256": base["streams"]["sha256"],
        "sha256": new["streams"]["sha256"],
        "latency_change_pct": round(100 * (new["e2e_s"] / base["e2e_s"] - 1), 3),
        **compare(path, ref, pcm(path), True),
    }


def piano(group):
    record, path = native(f"{group}_P08_5s_720")
    samples = pcm(path).mean(axis=1)
    sr = 44100
    beats = []
    for cue in CASES["P08", 5]["events"]:
        t = cue["s"]
        wave = samples[round((t + 0.02) * sr) : round((t + 0.38) * sr)]
        amps = np.abs(np.fft.rfft(wave * np.hanning(wave.size), sr))
        peaks, _ = find_peaks(amps, distance=10)
        top = sorted((i for i in peaks if 160 <= i <= 900), key=lambda i: -amps[i])[:4]
        beats.append(
            {
                "target_s": t,
                "peaks_hz_db": [
                    [int(i), round(float(20 * np.log10(amps[i] / amps[top[0]])), 2)] for i in top
                ],
            }
        )
    return {"sha256": record["streams"]["sha256"], "beats": beats}


def stills(key):
    video = load(RAW / (key + ".json"))["streams"]["video"]
    freq = float(Fraction(video["avg_frame_rate"]))
    trace = load(ROOT / "scores" / (key + ".json"))["video"]["trace"]
    spans = []
    for quiet, group in itertools.groupby(trace, key=lambda r: r[3] < 1):
        if quiet:
            rows = list(group)
            spans.append(
                {
                    "start_s": round(rows[0][0] - 1 / freq, 4),
                    "end_s": rows[-1][0],
                    "duration_s": round(len(rows) / freq, 4),
                    "frame_pairs": len(rows),
                }
            )
    return max(spans, key=lambda x: x["frame_pairs"], default=None)


def sheet(rows, filename, width=520, gap=0, crops=None):
    """Sample by timestamp; separate adjacent crops to prevent apparent cross-frame occlusions."""
    count = sum(len(t) for _, _, _, t in rows[0])
    h = round(9 * width / 16)
    canvas = Image.new("RGB", (count * (width + gap) + gap, (h + 33 + gap) * len(rows)), "#142339")
    draw = ImageDraw.Draw(canvas)
    for r, row in enumerate(rows):
        col = 0
        for group, scene, sec, times in row:
            key = f"{group}_{scene}_{sec}s_720"
            clip = frames(key, times)
            for t in times:
                x, y = gap + col * (width + gap), r * (h + 33 + gap)
                label = f"{scene} {sec}s   {LABEL.get(group, group)}"
                draw.text((x + 8, y + 6), label, font=font(16), fill="#a0eee2")
                draw.text((x + width - 74, y + 6), f"{t:.2f}s", font=font(16), fill="white")
                if crops and scene in crops:
                    img = ImageOps.contain(clip[t].crop(crops[scene]), (width, h), Image.Resampling.LANCZOS)
                    canvas.paste(img, (x + (width - img.width) // 2, y + 33))
                else:
                    canvas.paste(clip[t].resize((width, h), Image.Resampling.LANCZOS), (x, y + 33))
                col += 1
        assert col == count
    canvas.save(folder(SHEETS) / filename, compress_level=7)


def recheck():
    sheet(
        [
            [
                ("M", "P01", 5, [2.2]),
                ("MW", "P01", 5, [2.2]),
                ("M", "P05", 5, [4.64]),
                ("MD3", "P05", 5, [4.64]),
            ],
            [(g, "P06", 5, [4.2, 4.88]) for g in ("M", "MD3")],
            [(g, "P09", 5, [3.32, 3.4]) for g in ("M", "MD3")],
            [(g, "P09", 5, [3.32, 3.4]) for g in ("MW", "HS")],
            [("H4", "P10", 10, [4.125, 4.5, 4.833, 5])],
            [("HS", "P10", 10, [4.125, 4.5, 4.833, 5])],
        ],
        "recheck.png",
        gap=14,
        crops={"P09": (210, 110, 1110, 690), "P10": (0, 0, 832, 562)},
    )


def inspect():
    recheck()
    sheet(
        [
            [(g, scene, sec, times) for g in ("M", other)]
            for scene, sec, times, other in (
                ("P03", 5, [0.48, 4.6], "H4"),
                ("P07", 5, [3, 4.8], "H4"),
                ("P09", 5, [2.4, 3.4], "MD3"),
                ("P02", 10, [5, 9.9], "H4"),
                ("P10", 10, [4.8, 5], "H4"),
            )
        ],
        "diagnostic.png",
    )
    for sec, groups in (
        (10, ["M", "MF", "MN", "MS", "MW", "MD2", "MD3", "MD4", "MD3S4", "MD3S6"]),
        (15, ["M", "MF", "MD3", "MW"]),
    ):
        sheet(
            [
                [
                    (g, "P02", sec, [0.45 * sec, 0.75 * sec, 0.96 * sec]),
                    (g, "P10", sec, [0.48 * sec, 0.72 * sec, 0.90 * sec]),
                ]
                for g in groups
            ],
            f"edge_{sec}s.png",
            416,
        )


if __name__ == "__main__":
    d = load(ROOT / "data.json")
    assert not d["missing"], "Run data.py on the complete experiment first."
    result = {
        "protocol": {
            "scope": "Post-hoc checks only; never used to modify the masked scores or predeclared gate.",
            "direct": "SGLang vs SGLang, native CRF 18. Deltas are (target/base - 1)*100. Negative means faster.",
            "piano": "Mono at 44100 Hz, [target+20ms, target+380ms), Hann, zero-padded FFT at 1 Hz bins. "
            "Four strongest local maxima 160-900 Hz, minimum gap 10 Hz. Not F0 or note identification.",
            "stills": "Longest run with consecutive 384x216 grayscale frame MAE <1/255. "
            "A static composition, held action or occlusion need not be a playback stall.",
        },
        "direct": {s: [ablate(s, *pair) for pair in PAIRS] for s in EDGE},
        "piano": {g: piano(g) for g in MAIN},
        "stills": {k: stills(k) for k in d["quality"]},
    }
    write(ROOT / "diagnostics.json", result)
    inspect()
