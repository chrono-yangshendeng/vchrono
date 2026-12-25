#!/usr/bin/env python3
"""Bundle h3_model.js + calibration_data.json + template.html into self-contained index.html."""
from pathlib import Path
import json
import re

CALC_DIR = Path(__file__).resolve().parent
MODEL_JS = CALC_DIR / "h3_model.js"
CAL_JSON = CALC_DIR / "calibration_data.json"
TEMPLATE_HTML = CALC_DIR / "template.html"
OUT_HTML = CALC_DIR / "index.html"


def strip_esm_exports(js_src: str) -> str:
    """Convert ES module source into clean IIFE-safe inline browser JS."""
    # Remove `export default ...;`
    out = re.sub(r"^\s*export\s+default\s+[^;]+;\s*$", "", js_src, flags=re.MULTILINE)
    # Replace leading `export const|function|let|var` with plain declarations
    out = re.sub(r"^export\s+(?=(?:const|let|var|function|class)\b)", "", out, flags=re.MULTILINE)
    # Escape closing script tags if any ever appeared inside strings/comments
    out = out.replace("</script>", "<\\/script>")
    return out.strip()


def slim_record_for_ui(rec: dict) -> dict:
    """Keep all UI-rendered fields while omitting bulky per-sample audit traces from inline HTML."""
    out = {k: rec[k] for k in ("id", "source", "origin", "config", "notes") if k in rec}
    if "metrics" in rec:
        m = rec["metrics"]
        out["metrics"] = {
            k: m[k]
            for k in (
                "vram_gib",
                "e2e_latency_s",
                "total_fps",
                "per_gpu_fps",
                "denoise_latency_s",
                "vae_decode_latency_s",
                "host_rss_peak_gib",
                "gpu_power_avg_w",
            )
            if k in m
        }
    return out


def build() -> None:
    model_src = strip_esm_exports(MODEL_JS.read_text(encoding="utf-8"))
    cal_obj = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    ui_cal = dict(cal_obj)
    ui_cal["records"] = [slim_record_for_ui(r) for r in cal_obj.get("records", [])]
    cal_compact = json.dumps(ui_cal, ensure_ascii=False, separators=(",", ":")).replace("</script>", "<\\/script>")
    tpl = TEMPLATE_HTML.read_text(encoding="utf-8")

    if "/*__H3_MODEL_JS__*/" not in tpl or "/*__CALIBRATION_JSON__*/" not in tpl:
        raise ValueError("template.html is missing required build placeholders.")

    bundled = tpl.replace("/*__H3_MODEL_JS__*/", model_src, 1)
    bundled = bundled.replace("/*__CALIBRATION_JSON__*/", cal_compact, 1)
    OUT_HTML.write_text(bundled, encoding="utf-8")
    print(f"Built {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
