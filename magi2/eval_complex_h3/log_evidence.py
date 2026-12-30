"""Extract a narrow allowlist of engine facts; never copy free-form operator logs."""

import re
from collections import Counter

from experiment import PROFILES, server
from run import LOG, RAW, save

# Some kernels only report their first activation per server. Counts are log
# occurrence counts, not the number of attention calls, jobs or executed blocks.
RULES = {
    "sol_active": r"MAGI-2 Sol attention active on ([A-Za-z0-9_]+)",
    "sol_fallback": r"MAGI-2 CUDA Sol-Attn fallback \(([a-z_]+)\)",
    "sol_length_gate": r"(valid=\d+ < min_seq_len=\d+)",
    "cache_mask": r"SCM enabled: (\d+ compute steps, \d+ cache steps, policy=[a-z]+)",
    "cache_transformer": r"cache-dit enabled on transformer \((steps=\d+, Fn=\d+, Bn=\d+, rdt=[0-9.]+)\)",
    "subblock": r"(SubBlock heterogeneous BSA active)",
    "magi_tier": r"\[magi2\] base DiT streamed \d+ tensors in [0-9.]+s \(tier=([a-z0-9_]+)",
    "attention": r"Using (fa|sol_attn|subblock_sparse_attn) attention backend",
    "h3_online_adaln": r"MiniMax H3 AdaLN host tier: (\d+ pages x [0-9.]+ MiB)",
    "h3_encoder_gb": r"Loaded text_encoder: MiniMaxH3Qwen3VLEncoder .*?model size: ([0-9.]+) GB",
    "h3_steps": r"minimax_h3 denoise: *100%.*?\b49/(49)\b",
    "h3_weight_quant": r"\b(MXFP8|mxfp8)\b",
    "reported_oom": r"(?:CUDA |Torch\.cuda\.)(out of memory|OutOfMemoryError)",
    "dlo_retained": r"DLO OffloadPlan\(.*?(retain_resident_storage=True)",
    "bf16_saved": r"saved (M_P\d+_\d+s_720) ",
}


if __name__ == "__main__":
    data = {
        "interpretation": "Log markers, including startup and warmup; a marker is not a per-request kernel trace."
    }
    for g in sorted({server(g) for g in PROFILES}):
        f = LOG / (g + ".log")
        if not f.is_file():
            continue
        rows = [l for l in f.read_text(errors="replace").splitlines() if "GET /v1" not in l]
        text = "\n".join(rows)
        data[g] = {
            key: dict(hits) for key, regex in RULES.items() if (hits := Counter(re.findall(regex, text)))
        }
        print(g, {k: sum(v.values()) for k, v in data[g].items()})
    save(RAW / "engine_evidence.json", data)
