"""Assemble an offline, file://-friendly report with no runtime network requests."""

import base64
import io
import json

from PIL import Image

from data import build, load
from experiment import DEEP, ROOT
from portable import MANIFEST, clips, encoded


def attachments(d):
    """Also make the links work when the HTML is downloaded without the repository."""
    files = {}
    for name in [
        "config.json",
        "measurements.csv",
        "gate.json",
        "external.json",
        "README.md",
        "results.md",
        "summary.json",
        "pilot_notes.md",
        "raw/environment.json",
        "raw/engine_evidence.json",
        "raw/controls.json",
        "prompts/manifest.json",
    ]:
        files[name] = (ROOT / name).read_bytes().decode("utf-8")
    for item in load(ROOT / "prompts/manifest.json"):
        for tag in ("magi", "h3"):
            path = "prompts/" + item[tag]["file"]
            files[path] = (ROOT / path).read_text(encoding="utf-8")
        if item["first_frame"]:
            image = item["first_frame"]
            files[image] = base64.b64encode((ROOT / image).read_bytes()).decode("ascii")
    for key in d["quality"]:
        raw, score = f"raw/{key}.json", f"scores/{key}.json"
        files[raw] = (ROOT / raw).read_text(encoding="utf-8")
        files[score] = json.dumps(load(ROOT / score), ensure_ascii=False, separators=(",", ":"))
    if "diagnostics" in d["analysis"]:
        for key in ("edge_10s", "edge_15s", "diagnostic", "recheck"):
            buf = io.BytesIO()
            with Image.open(ROOT / "sheets" / f"{key}.png") as image:
                image.save(buf, "WEBP", quality=88)
            files[f"{key}.webp"] = base64.b64encode(buf.getvalue()).decode("ascii")
    return files


def page(d):
    web = ROOT / "web"
    html = (web / "template.html").read_text(encoding="utf-8")
    js = "\n".join((web / f).read_text(encoding="utf-8") for f in ("app.js", "player.js", "quality.js"))
    d.update(
        deep=DEEP,
        files=attachments(d),
        grids=[s for s in DEEP if (ROOT / "grids" / f"{s}_10s.mp4").exists()],
        sheets=[s for s in ("P02", "P10") if (ROOT / "sheets" / f"{s}_10s.png").exists()],
    )
    content = json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = html.replace("/* STYLES */", (web / "report.css").read_text(encoding="utf-8"))
    html = html.replace("/* LOGIC */", js).replace("__DATA__", content)
    videos = encoded(clips(d["quality"])) if MANIFEST.is_file() else ""
    html = html.replace("<!-- VIDEOS -->", videos)
    if not d["missing"] and not videos:
        raise ValueError("Run portable.py on the synchronized source videos before publication")
    assert len(html.encode()) < 50_000_000, "Standalone report exceeds publication size budget"
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    print("HTML bytes:", len(html.encode()))


if __name__ == "__main__":
    page(build())
