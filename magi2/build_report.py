"""Validate the exported measurements and build the offline-capable Pages report."""
import argparse
import base64
import json
import mimetypes
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "report"
MEDIA = ROOT / "compare_videos"
LABELS = [
    "BF16 · DLO R20", "FP8 Dense", "FP8 + Sol D3", "NVFP4 Mixed",
    "NVFP4 Mixed + S5", "NVFP4 Mixed + Sol D3 + S5", "NVFP4 W4A4 + S5",
    "NVFP4 Mixed + S5 · 预览",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect():
    metrics = read(MEDIA / "quality_metrics.json")
    clips = []
    for i, key in enumerate(sorted(metrics)):
        record = read(MEDIA / (key + ".json"))
        video = MEDIA / (key + ".mp4")
        require(key.startswith(f"{i+1:02}_") and record["id"] == key and video.stat().st_size, key)
        clips.append(dict(id=key, name=LABELS[i], time=record["e2e_s"],
                          engine="SGLang" if record["engine"] == "sglang" else "vLLM-Omni",
                          **metrics[key]))
    require(len(clips) == 8, "Missing clips")
    for name in ("00_side_by_side_6way_grid.mp4", "00_keyframe_flame_2.4s.png",
                 "00_keyframe_dialogue_7.0s.png"):
        require((MEDIA / name).stat().st_size, name)
    summary = read(ROOT / "summary_measured.json")
    evidence = read(ROOT / "log_observations.json")
    rows = summary["ok"] + summary["errors"]
    require(len(rows) == len({r["case_id"] for r in rows}) == 35, "Unexpected case count")
    for row in rows:
        key = row["case_id"]
        raw = read(ROOT / "results" / (key + ".json"))
        require(raw["case_id"] == key and raw["status"] == row["status"], key)
        require(raw["num_gpus"] == 4 and raw["workload"]["seconds"] == row["sec"], key)
        if row["status"] == "ok":
            require("GB200" in raw["hardware"] and raw["e2e_s"] == row["e2e_s"]
                    and raw["hw"]["peak_vram_gib"] == row["vram_gib"]
                    and raw["hw"]["mean_power_w_per_gpu"] == row["power_w"]
                    and raw["fps_effective"] == row["fps_eff"], key)
        elif key in evidence["oom"]:
            row["failure"] = "显存不足"
            row["reason"] = evidence["oom"][key]
        else:
            require("503" in raw["error"], key)
            row["failure"] = "HTTP 503"
            row["reason"] = "服务不可用，没有独立的显存不足证据"
    return dict(clips=clips, rows=rows, warmup=evidence["warmup"])


def embed_files(page):
    """Use one Blob per asset so the players can seek without a network."""
    paths = [*sorted(MEDIA.glob("*.mp4")), *sorted(MEDIA.glob("*.png")),
             MEDIA / "quality_metrics.json", *sorted((ROOT / "results").glob("*.json")),
             ROOT / "scripts/vivid_prompt.txt", ROOT / "revisions.json",
             ROOT / "log_observations.json", ROOT / "summary_measured.json"]
    assets = {
        p.relative_to(ROOT).as_posix(): [
            mimetypes.guess_type(p)[0], base64.b64encode(p.read_bytes()).decode("ascii")
        ] for p in paths
    }
    # Defer the grid and poster until their local URLs are available.
    page = page.replace('poster="compare_videos/', 'data-poster="compare_videos/')
    page = page.replace('src="compare_videos/', 'data-src="compare_videos/')
    script = """
const assets = ASSET_DATA;
const urls = new Map();
function localURL(name) {
  if (!urls.has(name)) {
    const [type, encoded] = assets[name];
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    urls.set(name,URL.createObjectURL(new Blob([bytes],{type})));
    delete assets[name];
  }
  return urls.get(name);
}
const movie = document.getElementById("gridMovie");
movie.poster = localURL(movie.dataset.poster);
movie.src = localURL(movie.dataset.src);
document.querySelectorAll("a[href]").forEach(a=>{
  const path=a.getAttribute("href");
  if(Object.hasOwn(assets,path)||urls.has(path)){
    if(a.hasAttribute("download")) a.download=path.split("/").pop();
    a.href=localURL(path);
  }
});
""".replace("ASSET_DATA", json.dumps(assets, separators=(",", ":")))
    page = page.replace('const file = c => "compare_videos/"+c.id+".mp4";',
                        'const file = c => localURL("compare_videos/"+c.id+".mp4");')
    page = page.replace('href="results/${r.case_id}.json"', 'href="${localURL("results/"+r.case_id+".json")}"')
    page = page.replace('download aria-label="下载', 'download="${c.id}.mp4" aria-label="下载')
    return page.replace("<script>const measurements", "<script>" + script + "const measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="also build a portable HTML with embedded MP4 files")
    args = parser.parse_args()
    data = json.dumps(collect(), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = (SOURCE / "template.html").read_text(encoding="utf-8")
    page = (template.replace("/* STYLES */", (SOURCE / "style.css").read_text(encoding="utf-8"))
            .replace("/* SCRIPT */", (SOURCE / "app.js").read_text(encoding="utf-8"))
            .replace("/* MEASUREMENTS */", data))
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    print("Built magi2/index.html from 35 benchmark records and 8 video samples")
    if args.offline:
        out = ROOT / "magi2-gb200-offline.html"
        out.write_text(embed_files(page), encoding="utf-8")
        # Constant timestamp to avoid changes from rebuilding the same bundle.
        with zipfile.ZipFile(out.with_suffix(".zip"), "w") as archive:
            archive.writestr(zipfile.ZipInfo(out.name), out.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        print(f"Built {out.name} ({out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
