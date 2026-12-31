"""Frame-matched media for the offline review desk. No metrics are taken from proxies."""

import argparse
import json
import sys

import av

from experiment import CASES, HERE, digest, save

RBA = HERE.parent / "eval_rba_sparse"
A1 = HERE.parent / "eval_complex_h3"
sys.path.insert(0, str(RBA))
import media as b1

NAMES = {
    "B": "LightX2V BF16 / FA4",
    "F": "LightX2V FP8 / FA4",
    "T": "FP8 / Dense Sage2",
    "W": "Dense Sage2 + Wave",
    "Z": "Sparse Sage2 / 0%",
    "S80": "Sparse Sage2 / 80%",
    "S90": "Sparse Sage2 / 90%",
    "S95": "Sparse Sage2 / 95%",
    "G": "Progressive / 16 + 4",
    "P": "RBA Protect104",
    "SF": "SGLang D3 + S5",
    "H4": "H3 BF16",
    "HS": "H3 SubBlock + Cache",
}
b1.LABEL.update(NAMES)
b1.TIMES.update(
    P01=[0.08, 0.28, 0.50, 0.92],
    P06=[0.10, 0.44, 0.68, 0.91],
    P11=[0, 0.22, 0.48, 0.86],
    P12=[0, 0.22, 0.48, 0.88],
)
LAYOUTS = {
    "core": ["B", "S80", "S90", "S95"],
    "sweep": ["T", "S80", "S90", "S95"],
    "cross": ["B", "S90", "P", "SF"],
    "progressive": ["B", "T", "S80", "G"],
}


def original(group, scene, sec):
    folder, prefix = HERE, group + "8"
    if group in ("P", "SF"):
        folder, prefix = RBA, "P15" if sec == 15 and group == "P" else group
    if group in ("H4", "HS"):
        folder, prefix = A1, group
    key = f"{prefix}_{scene}_{sec}s_720"
    p = folder / "native" / (key + ".mp4")
    meta = folder / "raw" / (key + ".json")
    if not meta.exists() or not p.exists():
        return None
    record = json.loads(meta.read_text())
    assert record["seed"] == 42 and record["streams"]["sha256"] == digest(p), key
    return p


def proxy(src, name, sec, h3):
    target = HERE / "clips" / name
    if not target.exists():
        # Letterbox H3. Only the review copy is resampled to the common player clock.
        vf = (
            "scale=448:246:flags=lanczos,pad=448:252:0:2,fps=25"
            if h3
            else "scale=448:252:flags=lanczos"
        )
        b1.encode(
            [
                "-i",
                str(src),
                "-t",
                str(sec),
                "-vf",
                vf + ",setsar=1",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "25",
                "-maxrate",
                "355k",
                "-bufsize",
                "430k",
                "-g",
                "25",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-b:a",
                "80k",
            ],
            target,
        )
    with av.open(str(target)) as f:
        assert len(f.streams.audio) == 1 and f.streams.video[0].frames == sec * 25
    return {
        "path": str(target.relative_to(HERE)),
        "sha256": digest(target),
        "source": digest(src),
    }


def render(scene, sec, only):
    stem = f"{scene}_{sec}s"
    clips = {k: original(k, scene, sec) for k in NAMES}
    clips = {k: path for k, path in clips.items() if path is not None}
    frame_ids = b1.frame_numbers(scene, sec)
    data = {"frames": frame_ids, "clips": {}, "grids": {}}
    if "clips" in only:
        for k, src in clips.items():
            data["clips"][k] = proxy(
                src, stem + "_" + k + ".mp4", sec, k in ("H4", "HS")
            )
    if "sheets" in only:
        order = [
            k for k in ("B", "T", "S80", "S90", "S95", "G", "P", "SF") if k in clips
        ]
        if len(order) >= 2:
            target = HERE / "sheets" / (stem + ".png")
            b1.contact(scene, sec, [(k, clips[k]) for k in order], target, False)
            data.update(
                sheet=str(target.relative_to(HERE)), order=order, sha256=digest(target)
            )
    if "grids" in only:
        for kind, order in LAYOUTS.items():
            if not all(k in clips for k in order):
                continue
            target = HERE / "grids" / f"{stem}_{kind}.mp4"
            if not target.exists():
                b1.quad([(k, clips[k]) for k in order], sec, target)
            with av.open(str(target)) as f:
                assert (
                    f.streams.video[0].frames == sec * 25 and len(f.streams.audio) == 4
                )
                for stream, tag in zip(f.streams.audio, order, strict=True):
                    assert stream.metadata["handler_name"] == NAMES[tag]
                    assert (
                        stream.codec_context.name == "aac"
                        and stream.codec_context.channels == 2
                    )
            data["grids"][kind] = {
                "path": str(target.relative_to(HERE)),
                "tracks": order,
                "sha256": digest(target),
                "size": target.stat().st_size,
            }
    print(stem, list(clips), list(data["grids"]), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", default=["clips", "sheets", "grids"])
    parser.add_argument("--case", nargs="*")
    args = parser.parse_args()
    manifest = HERE / "media.json"
    info = json.loads(manifest.read_text()) if manifest.exists() else {}
    for case in [*CASES, ("P02", 15)]:
        key = f"{case[0]}_{case[1]}s"
        if args.case and key not in args.case:
            continue
        item = render(*case, args.only)
        current = info.setdefault(key, {})
        for k, value in item.items():
            if k in ("grids", "clips") and k not in args.only:
                continue
            current[k] = value
        save(manifest, info)
