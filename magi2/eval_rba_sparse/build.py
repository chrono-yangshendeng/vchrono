"""Assemble a self-contained offline report; no CDN dependencies or requests."""

import base64
import io
import json
import re

from PIL import Image

from charts import COLORS
from corpus import A1, BASE, LABEL, MAGI, key, link, load, native_records
from measure import CONFIG, HERE, save, sha

WEB = HERE / "web"
OUT = HERE / "index.html"


def encode(x):
    return json.dumps(
        x, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")


def uri(path, *, sheet=False):
    if sheet:
        img = Image.open(path).convert("RGB")
        img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        buff = io.BytesIO()
        img.save(buff, "JPEG", optimize=True, quality=88)
        data, mime = buff.getvalue(), "image/jpeg"
    else:
        data, mime = path.read_bytes(), "image/png"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def assets(panels):
    files = {f.stem: uri(f) for f in sorted((HERE / "charts").glob("*.png"))}
    for name, asset in (
        ("long", "long"),
        ("four", "four"),
        ("sol", "sol"),
        ("particles", "particles"),
        ("detail", "detail"),
        ("speech", "lips"),
    ):
        p = HERE / "sheets" / (name + ".png")
        if p.exists():
            files[asset] = uri(p, sheet=True)
    videos, hashes = {}, {}
    existing = None
    for panel in panels:
        s, sec = panel["scene"], panel["seconds"]
        slug = f"{s}_{sec}s"
        files[f"{s}_{sec}"] = uri(HERE / "sheets" / (slug + ".png"), sheet=True)
        for group in panel["rows"]:
            k = key(group, s, sec)
            p = HERE / "clips" / (k + ".mp4")
            if p.exists():
                raw = p.read_bytes()
                videos[k] = base64.b64encode(raw).decode("ascii")
            else:
                if existing is None:
                    tag = '<script type="application/json" id="assets">'
                    existing = json.loads(
                        OUT.read_text().split(tag, 1)[1].split("</script>", 1)[0]
                    )
                videos[k] = existing["video"][k]
                raw = base64.b64decode(videos[k], validate=True)
                assert sha(raw) == load(HERE / "previews.json")[k]["sha256"]
            hashes[k] = {"sha256": sha(raw), "bytes": len(raw)}
    save(HERE / "previews.json", hashes)
    return {**files, "video": videos}


def results():
    software, failures, runs = {}, [], {}
    reports = sorted((HERE / "runs").glob("*.json"))
    descriptions = load(HERE / "findings.json")["failures"]
    for f in reports:
        name = f.stem.split("_")[0]
        item = load(f)
        if f.name.endswith(".env.json"):
            software[name] = item
            continue
        runs[f.stem] = {field: item[field] for field in ("profile", "jobs")}
        if item["exit"]:
            end = item["events"][-1] if item["events"] else {}
            trace = item.get("failed") or item.get("init") or {}
            failures.append(
                {
                    "run": f.stem,
                    "name": end.get("id", name),
                    "peak": trace.get("peak_gib"),
                    "message": descriptions.get(
                        f.stem, " / ".join(item["failure"]["markers"])
                    ),
                }
            )
    return software, failures, runs


def main():
    data = load(HERE / "data.json")
    panels = load(HERE / "media.json")
    software, failures, runs = results()
    sources = [
        [link(A1 / "measurements.csv"), "A1 · 复杂镜头与 MiniMax H3 原始测量"],
        [link(MAGI / "summary_measured.json"), "首轮 · 标准样例汇总"],
        [link(MAGI / "compare_videos/quality_metrics.json"), "首轮 · 雨夜夜市"],
        [
            link(MAGI.parent / "minimax-h3/benchmarks/gb200_e.md"),
            "MiniMax H3 · GB200-E",
        ],
    ]
    external = load(HERE / "external.json")
    sources.extend([url, name] for name, url in external["sources"].items())
    data.update(
        config=CONFIG,
        media=panels,
        machine=load(HERE / "machine.json"),
        raw={r["id"]: r for r in native_records()},
        labels=LABEL,
        colors=COLORS,
        base=BASE,
        software=software,
        runs=runs,
        failures=failures,
        speech=load(HERE / "speech.json"),
        faces=load(HERE / "faces.json"),
        diagnostics=load(HERE / "diagnostics.json")["results"],
        paired=load(HERE / "paired.json"),
        extensions=load(HERE / "extensions.json"),
        copy=load(HERE / "findings.json"),
        links=sources,
        external=external,
        csv=(HERE / "measurements.csv").read_text(),
        qcsv=(HERE / "quality.csv").read_text(),
        dual=load(HERE / "dual/summary.json")
        if (HERE / "dual/summary.json").exists()
        else [],
    )
    app = "\n".join(
        (WEB / filename).read_text() for filename in ("report.js", "player.js")
    )
    html = (
        (WEB / "template.html")
        .read_text()
        .replace("/* CSS */", (WEB / "report.css").read_text())
    )
    html = (
        html.replace("/* APP */", app)
        .replace("__DATA__", encode(data))
        .replace("__ASSETS__", encode(assets(panels)))
    )
    assert not re.search(r'<(?:img|script|video)\s+src="https?:', html)
    assert len(html.encode()) < 99_000_000
    OUT.write_text(html)
    print(OUT.name, OUT.stat().st_size, "bytes /", len(panels), "panels")


if __name__ == "__main__":
    main()
