#!/usr/bin/env python3
"""Merge sanitized Step 2 measured JSON results into calibration_data.json."""
from pathlib import Path
import json
import re
import sys

CALC_DIR = Path(__file__).resolve().parent
CAL_PATH = CALC_DIR / "calibration_data.json"
RESULTS_ROOT = CALC_DIR.parent / "benchmarks" / "results"

FORBIDDEN_RE = re.compile(
    r"(woa\.com|tencent|juliandeng|apdcephfs|taijifs|28\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|11\.\d+\.\d+\.\d+|/Users/|/home/yangshen)",
    re.IGNORECASE,
)


def main() -> None:
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    # Preserve existing public anchors and any prior measured records by id
    records_by_id = {}
    order = []
    for rec in cal.get("records", []):
        rid = rec["id"]
        records_by_id[rid] = rec
        order.append(rid)

    added = 0
    updated = 0
    for jf in sorted(RESULTS_ROOT.rglob("*.json")):
        raw = jf.read_text(encoding="utf-8")
        m = FORBIDDEN_RE.search(raw)
        if m:
            print(f"ERROR: Sensitive string '{m.group(0)}' found in {jf}", file=sys.stderr)
            raise SystemExit(1)
        rec = json.loads(raw)
        if rec.get("source") != "measured" or "id" not in rec or "config" not in rec or "metrics" not in rec:
            print(f"SKIP non-calibration JSON: {jf}")
            continue
        rid = rec["id"]
        if rid in records_by_id:
            records_by_id[rid] = rec
            updated += 1
        else:
            records_by_id[rid] = rec
            order.append(rid)
            added += 1

    cal["records"] = [records_by_id[rid] for rid in order]
    # Sync calibrated MFU values from Step 2 GB200-E & H20 96G empirical results
    arch_mfu = cal.get("model_calibration", {}).get("perf", {}).get("arch_mfu", {})
    if "sm_90_h20" in arch_mfu:
        arch_mfu["sm_90_h20"]["linear_fp8"] = 0.85
        arch_mfu["sm_90_h20"]["note"] = "H20 / H20-3e compute-capped at 148 BF16 / 296 FP8 TFLOPS (calibrated on 18 H20 96G measured points)"
    if "sm_100" in arch_mfu:
        arch_mfu["sm_100"]["linear_fp8"] = 0.44
        arch_mfu["sm_100"]["note"] = "B200 / GB200 Blackwell (calibrated on 34 GB200-E measured points + InferenceX)"
    if "sm_103" in arch_mfu:
        arch_mfu["sm_103"]["linear_fp8"] = 0.44

    CAL_PATH.write_text(json.dumps(cal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pub = sum(1 for r in cal["records"] if r.get("source") == "public_anchor")
    meas = sum(1 for r in cal["records"] if r.get("source") == "measured")
    print(f"Merged Step 2 results into {CAL_PATH}: +{added} added, {updated} updated (total {len(cal['records'])}: {pub} public_anchor, {meas} measured)")


if __name__ == "__main__":
    main()
