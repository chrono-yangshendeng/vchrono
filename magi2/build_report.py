"""Validate the exported measurements and build the offline-capable Pages report."""
import json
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


def main():
    data = json.dumps(collect(), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = (SOURCE / "template.html").read_text(encoding="utf-8")
    page = (template.replace("/* STYLES */", (SOURCE / "style.css").read_text(encoding="utf-8"))
            .replace("/* SCRIPT */", (SOURCE / "app.js").read_text(encoding="utf-8"))
            .replace("/* MEASUREMENTS */", data))
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    print("Built magi2/index.html from 35 benchmark records and 8 video samples")


if __name__ == "__main__":
    main()
