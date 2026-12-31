"""Package interactive HTML with native-derived proxies, figures and CSVs (no CDN)."""

import base64
import hashlib
import json
from functools import cache

from charts import COLORS, SUBSET
from experiment import HERE, STOCK, digest
from records import load, read
from render import A1, LAYOUTS, NAMES


def encode(path):
    return base64.b64encode(path.read_bytes()).decode()


def technical(data):
    hw = load(HERE / "machine.json")
    versions = {
        k: v
        for k, v in hw["packages"].items()
        if k.lower()
        in (
            "torch",
            "triton",
            "transformers",
            "flash-attn-4",
            "qtorch",
            "safetensors",
            "nvidia-cutlass-dsl",
            "torchvision",
            "av",
            "flashinfer-python",
            "nvidia-cudnn-cu13",
            "nvidia-ml-py",
        )
    }
    profiles = {}
    for path in sorted((HERE / "config").glob("*.json")):
        src = load(path)
        key = f"{src['group']} / {src['cards']} GPU / {len(src['resident'])} resident"
        profiles[key] = src["config"]
    lock = load(HERE.parent / "eval_rba_sparse/matrix.json")
    fixed = lock["checkpoints"]
    tech = {
        "LightX2V": data["lightx2v"],
        "history": data["history"],
        "Python": hw["python"],
        "toolkit": hw["toolkit"],
        "hardware": hw["gpu"],
        "packages": versions,
        "weights": fixed,
        "stock": STOCK,
        "commands": load(HERE / "findings.json")["commands"],
        "adapted": profiles,
    }
    return json.dumps(tech, indent=2, ensure_ascii=False)


@cache
def archived_media():
    """A public checkout contains the verified proxies in the HTML, not twice."""
    page = (HERE / "index.html").read_text()
    payload = page.split('<script id="payload" type="application/json">', 1)[1]
    return json.loads(payload.split("</script>", 1)[0])["media"]


def videos():
    source = {(r["scene"], r["seconds"]): r for r in load(A1 / "prompts/manifest.json")}
    notes = load(HERE / "observations.json")
    speech = load(HERE / "speech.json")["results"]
    faces = load(HERE / "faces.json")["results"]
    result = {}
    for key, item in load(HERE / "media.json").items():
        scene, dur = key.split("_")
        sec = int(dur[:-1])
        layout = {**LAYOUTS, "h3": ["B", "S90", "H4", "HS"]}
        valid = {
            k: v for k, v in layout.items() if all(tag in item["clips"] for tag in v)
        }
        if not valid:
            continue
        if scene == "WOK":
            caption = (HERE.parent / "scripts/vivid_prompt.txt").read_text()
            title = "雨夜夜市"
        else:
            entry = source[scene, sec]
            caption = entry["inspect"] + "\n\n"
            if entry["first_frame"]:
                caption += "首帧：" + entry["first_frame"] + "\n\n"
            caption += (A1 / "prompts" / entry["magi"]["file"]).read_text()
            caption += (
                "\n\nH3 · 对齐文本\n"
                + (A1 / "prompts" / entry["h3"]["file"]).read_text()
            )
            title = entry["title"]
        row = {
            "title": f"{scene}  {title} · {sec}s",
            "sec": sec,
            "prompt": caption,
            "clips": {},
            "layouts": valid,
            "note": notes[key],
            "speech": [],
            "frames": item["frames"],
            "grids": item["grids"],
            "sheet": item["sheet"],
        }
        for tag, clip in item["clips"].items():
            path = HERE / clip["path"]
            if path.exists():
                assert digest(path) == clip["sha256"]
                row["clips"][tag] = encode(path)
            else:
                video = archived_media()[key]["clips"][tag]
                assert (
                    hashlib.sha256(base64.b64decode(video)).hexdigest()
                    == clip["sha256"]
                )
                row["clips"][tag] = video
            sample = next(
                (
                    (name, r)
                    for name, r in speech.items()
                    if r["sha256"] == clip["source"]
                    and name.endswith("_" + key + "_720")
                ),
                None,
            )
            if not sample:
                continue
            name, record = sample
            face = faces.get(name, {}).get("summary", {})
            gap = []
            for window in face.get("windows", []):
                if "p90_left_right" in window:
                    gap.append("/".join(f"{x:.2f}" for x in window["p90_left_right"]))
                else:
                    gap.append("—")
            row["speech"].append(
                {
                    "group": tag,
                    "text": record["text"],
                    "cer": record["cer"],
                    "valid": f"{face['usable']}/{face['frames']}" if face else "—",
                    "gap": " · ".join(gap) or "—",
                }
            )
        result[key] = row
    return result


def main():
    data = load(HERE / "data.json")
    details = {}
    for row in data["measured"]:
        r = load(HERE / row["path"])
        details[r["id"]] = {
            "rank0": r["ranks"][0],
            "streams": r["streams"],
            "runner": r["runner_stages"],
        }
    figures = {p.stem: encode(p) for p in (HERE / "charts").glob("*.png")}
    csvs = {
        name: (HERE / (name + ".csv")).read_text()
        for name in (
            "history",
            "measurements",
            "quality",
            "controls",
            "effects",
            "bridge",
        )
    }
    paired = {
        r["id"]: {
            key: float(r[key])
            for key in ("psnr_db", "ssim", "lpips", "pcm_cos", "stft_cos")
        }
        for r in read(HERE / "controls.csv")
    }
    content = {
        "data": data,
        "paired": paired,
        "names": NAMES,
        "common": SUBSET,
        "palette": COLORS,
        "images": figures,
        "csv": csvs,
        "findings": load(HERE / "findings.json"),
        "config": technical(data),
        "details": details,
        "media": videos(),
    }
    body = json.dumps(
        content, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    ).replace("<", "\\u003c")
    template = (HERE / "report.html.in").read_text()
    assert template.count("__REPORT__") == 1
    doc = template.replace("__REPORT__", body)
    dest = HERE / "index.html"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(doc)
    assert tmp.stat().st_size < 98_000_000
    tmp.replace(dest)
    print("cases", len(content["media"]), "bytes", dest.stat().st_size)


if __name__ == "__main__":
    main()
