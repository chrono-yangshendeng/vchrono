"""Generate a self-contained interactive report from validated records; no network at viewing time."""

import base64
import json
import os
import subprocess

import imageio_ffmpeg

from baselines import rows
from check_env import HERE
from run import load


def embed(raw, mime):
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def clips():
    ff = os.getenv("FFMPEG") or imageio_ffmpeg.get_ffmpeg_exe()
    result = {}
    for scene in ("P01", "P02"):
        p = HERE / "media" / f"{scene}.mp4"
        sound = []
        for i in range(3):
            data = subprocess.check_output(
                [
                    ff,
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(p),
                    "-map",
                    f"0:a:{i}",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "frag_keyframe+empty_moov+default_base_moof",
                    "-f",
                    "mp4",
                    "-",
                ]
            )
            sound.append(embed(data, "audio/mp4"))
        result[scene] = {"video": embed(p.read_bytes(), "video/mp4"), "audio": sound}
    return result


def payload():
    full = load(HERE / "scaling.json")
    initial = load(HERE / "initial.json")
    samples = [x for x in load(HERE / "measurements.json") if x["steps"] == 16]
    raw_steps = rows(HERE / "steps.csv")
    ready = {x["id"] for x in samples}
    charts = {
        p.stem.split("-")[0]: embed(p.read_bytes(), "image/png")
        for p in sorted((HERE / "charts").glob("*.png"))
    }
    photos = {p.stem: embed(p.read_bytes(), "image/png") for p in sorted((HERE / "media").glob("*.png"))}
    exports = {}
    for name in (
        "measurements",
        "scaling",
        "initial",
        "cost",
        "quality",
        "steps",
        "distributions",
        "layers",
        "limits",
        "failures",
    ):
        f = HERE / f"{name}.csv"
        if f.exists() and (raw := f.read_bytes()).count(b"\n") > 1:
            exports[f.name] = embed(raw, "text/csv")
    quality = load(HERE / "quality.json")
    if (HERE / "stable_quality.json").exists():
        quality["scores"].extend(load(HERE / "stable_quality.json")["scores"])
    return {
        "scaling": full,
        "initial": initial,
        "measurements": samples,
        "cost": load(HERE / "cost.json"),
        "dp": load(HERE / "concurrency.json"),
        "failures": rows(HERE / "failures.csv"),
        "limits": rows(HERE / "limits.csv"),
        "profiles": load(HERE / "roofline.json"),
        "kernels": load(HERE / "kernels.json"),
        "replays": load(HERE / "replay.json"),
        "steps": [x for x in raw_steps if x["id"] in ready],
        "quality": quality,
        "charts": charts,
        "photos": photos,
        "clips": clips(),
        "exports": exports,
        "scene_notes": {
            "P01": "鼓手、红鼓、白塔、蓝拱门都在。4.88 s 背带交叉形状和拱门内细线不同；8.40 s 白塔位置有偏移。",
            "P02": "首帧段均可见铁环与窗；4.88 s 骑手、拱洞和条纹雨棚的相对位置发生变化。后段仍是贴地追轮。",
            "P04": "红衣、黄圆箱、蓝衣与黑伞的归属在抽帧中一致；柱后遮挡的范围和步态不同。此题只在 B1 和 B4 中出现。",
            "P07": "霓虹灯和票根均能认出 LUNA 27。字距、纸边、手套位置与印章细节有变；印章小字不作为可读性通过证据。",
        },
    }


if __name__ == "__main__":
    data = payload()
    source = (HERE / "report.template").read_text()
    assert source.count("{{DATA}}") == 1
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    output = HERE / "index.html"
    output.write_text(source.replace("{{DATA}}", text))
    print(output.name, output.stat().st_size, "bytes", len(data["measurements"]), "batches")
