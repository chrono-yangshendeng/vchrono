#!/usr/bin/env python3
"""MiniMax H3 Step 0 Configuration Matrix Validator & Pruner.

Loads `baselines.yaml` and `checkpoints.yaml` from the same directory, verifies
manifest integrity against `minimax-h3/docs/serving-benchmark-plan.md`, runs
built-in regression checks for every Section 4.2 hard exclusion rule and
empirical VRAM anchor, expands Tracks 0-4 across all target GPUs, prunes
illegal/OOM combinations, and prints a per-GPU x per-track executable summary.

Usage:
    python3 minimax-h3/configs/validate_matrix.py
    python3 minimax-h3/configs/validate_matrix.py --gpu h800_80g --track track0_dense_baseline
    python3 minimax-h3/configs/validate_matrix.py --show-pruned
    python3 minimax-h3/configs/validate_matrix.py --json
    python3 minimax-h3/configs/validate_matrix.py --json --include-cases
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

CONFIG_DIR = Path(__file__).resolve().parent
BASELINES_PATH = CONFIG_DIR / "baselines.yaml"
CHECKPOINTS_PATH = CONFIG_DIR / "checkpoints.yaml"

NEAR_OOM_UTILIZATION_THRESHOLD = 0.92
VALID_TP_VALUES = (1, 2, 4, 8)
H3_NUM_HEADS = 56
EXPECTED_ACTIVE_SUBMODULES = (
    "sglang",
    "vllm-omni",
    "InferenceX",
    "MiniMax-H3",
    "FastVideo",
    "vdn-minimax-h3",
    "Spark-H3",
    "Sana-sol-engine",
)
EXPECTED_DEFERRED_SUBMODULES = ("LightX2V", "Miowtion")
EXPECTED_H3_BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"


@dataclass(frozen=True)
class MatrixCase:
    """Single candidate benchmark configuration."""

    track_id: str
    gpu_id: str
    checkpoint_id: str
    engine: str
    topology_id: str
    total_gpus: int
    nnodes: int
    dp: int
    tp: int
    ulysses: int
    ring: int
    allgather_kv: int
    use_fsdp_or_hsdp: bool
    cfg_parallel: int
    interconnect: str
    quantization: str
    offload_profile: str
    attention_backend: str
    cache_mode: str
    workload_id: str
    concurrency: int
    concurrency_mode: str
    sweep_axis: str = "core"


@dataclass(frozen=True)
class RuleViolation:
    code: str
    message: str


@dataclass(frozen=True)
class VramEstimate:
    resident_weights_gib: float
    encode_stage_gib: float
    denoise_stage_gib: float
    vae_stage_gib: float
    peak_stage_gib: float
    runtime_base_gib: float
    estimated_peak_gib: float
    usable_vram_gib: float
    utilization: float
    status: str  # "OK", "NEAR_OOM", "OOM"
    dominant_stage: str


@dataclass
class ValidationResult:
    case: MatrixCase
    executable: bool
    rule_violations: List[RuleViolation] = field(default_factory=list)
    oom_violation: Optional[RuleViolation] = None
    warnings: List[str] = field(default_factory=list)
    vram: Optional[VramEstimate] = None


def load_yaml_file(path: Path) -> Dict[str, Any]:
    """Load a YAML file via PyYAML (with clear error if PyYAML is missing)."""
    if yaml is None:
        raise RuntimeError(
            f"PyYAML is required to parse {path}. Install with `pip install pyyaml`."
        )
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}")
    return data


def index_checkpoints(ckpt_doc: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Return (id -> checkpoint dict, id -> group name)."""
    by_id: Dict[str, Dict[str, Any]] = {}
    group_by_id: Dict[str, str] = {}
    groups = ckpt_doc.get("groups", {})
    for group_name, entries in groups.items():
        for entry in entries:
            cid = entry["id"]
            if cid in by_id:
                raise ValueError(f"Duplicate checkpoint id: {cid}")
            by_id[cid] = entry
            group_by_id[cid] = group_name
    return by_id, group_by_id


# -----------------------------------------------------------------------------
# Manifest Integrity Verification
# -----------------------------------------------------------------------------
def verify_manifest_integrity(
    baselines: Dict[str, Any],
    checkpoints_doc: Dict[str, Any],
) -> List[str]:
    """Verify consistency of baselines.yaml and checkpoints.yaml against plan facts."""
    errors: List[str] = []

    # 1. Submodules: exactly 8 confirmed active + 2 deferred
    active_subs = [s["id"] for s in baselines.get("submodules", []) if s.get("enabled")]
    deferred_subs = [s["id"] for s in baselines.get("deferred_submodules", []) if not s.get("enabled")]
    if tuple(active_subs) != EXPECTED_ACTIVE_SUBMODULES:
        errors.append(
            f"Active submodules mismatch: got {active_subs}, expected {list(EXPECTED_ACTIVE_SUBMODULES)}"
        )
    if tuple(deferred_subs) != EXPECTED_DEFERRED_SUBMODULES:
        errors.append(
            f"Deferred submodules mismatch: got {deferred_subs}, expected {list(EXPECTED_DEFERRED_SUBMODULES)}"
        )

    # 2. Hardware profiles: all 7 SKUs present with consistent interconnects
    expected_gpus = {
        "h800_80g",
        "h20_96g",
        "h20_3e_141g",
        "rtx_pro_6000_server_96g",
        "rtx_pro_6000_ws_96g",
        "b200_180g",
        "b300_288g",
    }
    hw_profiles = baselines.get("hardware_profiles", {})
    missing_gpus = expected_gpus - set(hw_profiles.keys())
    if missing_gpus:
        errors.append(f"Missing hardware profiles: {sorted(missing_gpus)}")
    for gid, gpu in hw_profiles.items():
        if gpu["sm_cc"] == "sm_120" and gpu["intra_node_interconnect"] != "pcie_gen5":
            errors.append(f"{gid} (sm_120) must use pcie_gen5 intra-node interconnect")
        if gpu["sm_cc"] == "sm_90" and (gpu.get("supports_nvfp4") or gpu.get("supports_trtllm_attn")):
            errors.append(f"{gid} (sm_90) cannot support native nvfp4 or trtllm_attn")
        if gpu["sm_cc"] == "sm_103" and gpu.get("supports_int8_tc"):
            errors.append(f"{gid} (sm_103) must have supports_int8_tc=false")

    # 3. Exact H3 token math on all workloads
    arch = baselines["model_architecture"]
    for wid, wl in baselines.get("workloads", {}).items():
        t_sec = wl["duration_sec"]
        fps = wl["fps"]
        n_idx = math.ceil(max(round(fps * t_sec) - arch["video_temporal_aligned_offset"], 0) / arch["video_temporal_aligned_stride"])
        f_aligned = arch["video_temporal_aligned_stride"] * n_idx + arch["video_temporal_aligned_offset"]
        f_lat = arch["video_temporal_latent_stride"] * n_idx + arch["video_temporal_latent_offset"]
        if wl["height"] % arch["video_spatial_compression"] != 0 or wl["width"] % arch["video_spatial_compression"] != 0:
            errors.append(f"Workload {wid}: H/W must be divisible by 32")
        n_vid = f_lat * (wl["height"] // arch["video_spatial_compression"]) * (wl["width"] // arch["video_spatial_compression"])
        n_aud = 2 * round((f_aligned / fps) * arch["audio_tokens_per_sec_per_channel"])
        n_total = n_vid + n_aud + wl["N_txt_assumed"]
        align = arch["packed_sequence_alignment"]
        n_packed = math.ceil(n_total / align) * align
        for field_name, computed in (
            ("F_aligned", f_aligned),
            ("F_lat", f_lat),
            ("N_vid", n_vid),
            ("N_aud", n_aud),
            ("N_total", n_total),
            ("N_total_packed_64", n_packed),
        ):
            if wl[field_name] != computed:
                errors.append(
                    f"Workload {wid}.{field_name} mismatch: yaml={wl[field_name]} vs formula={computed}"
                )

    # 4. Checkpoint required schema & invariants
    required_ckpt_fields = (
        "id",
        "hf_repo",
        "subpath_or_variant",
        "nfe",
        "cfg_branches",
        "sparse_type",
        "modalities",
        "engines",
        "requires_blackwell",
        "exact_cli_hint",
    )
    by_id, group_by_id = index_checkpoints(checkpoints_doc)
    for cid, ckpt in by_id.items():
        for req in required_ckpt_fields:
            if req not in ckpt:
                errors.append(f"Checkpoint {cid} missing required field '{req}'")
        if ckpt.get("cfg_branches") != 1:
            errors.append(f"Checkpoint {cid} must have cfg_branches=1 (H3 is CFG-distilled)")
        if group_by_id[cid] == "deferred_future" and ckpt.get("enabled", True):
            errors.append(f"Deferred checkpoint {cid} must have enabled=false")

    h3_base = by_id.get("h3_base")
    if not h3_base or h3_base.get("hf_revision") != EXPECTED_H3_BASE_REVISION:
        errors.append(f"h3_base must pin hf_revision={EXPECTED_H3_BASE_REVISION}")

    # 5. Attention backend consistency between engines and taxonomy
    taxonomy = baselines.get("attention_backends", {})
    for engine_id, engine_cfg in baselines.get("engines", {}).items():
        for bname in engine_cfg.get("cli_templates", {}).get("attention_backends", {}):
            if bname not in taxonomy:
                errors.append(f"Engine {engine_id} backend '{bname}' missing from attention_backends taxonomy")
            elif taxonomy[bname]["engine"] != engine_id:
                errors.append(f"Taxonomy engine mismatch for backend '{bname}'")

    return errors


# -----------------------------------------------------------------------------
# Analytical Resident & Peak VRAM Estimator (Plan Section 5.3)
# -----------------------------------------------------------------------------
def estimate_vram(
    case: MatrixCase,
    baselines: Dict[str, Any],
    ckpt: Dict[str, Any],
) -> VramEstimate:
    """Estimate per-GPU peak VRAM (GiB) across encode / denoise / VAE decode stages."""
    vm = baselines["model_architecture"]["vram_model_gib"]
    gpu = baselines["hardware_profiles"][case.gpu_id]
    offload = baselines["offload_profiles"][case.offload_profile]
    wl = baselines["workloads"][case.workload_id]

    replica_gpus = max(1, case.tp * case.ulysses * case.ring * case.allgather_kv)
    dit_shard = replica_gpus if case.use_fsdp_or_hsdp else case.tp
    te_shard = min(replica_gpus, 8) if offload["encoder_fold"] else 1

    # 1. DiT Core weight footprint (unsharded GiB)
    q = case.quantization
    if q == "bf16":
        dit_core_full = vm["dit_core_bf16"]
        adaln_full = vm["adaln_full_bf16"]
        te_full = vm["text_encoder_bf16"]
        prefetch_buf = vm["layerwise_prefetch_slot_bf16"]
        vdn_extra = ckpt.get("extra_vram_bf16_gib", 0.0)
    elif q in ("fp8", "mxfp8"):
        dit_core_full = vm["dit_core_fp8"] + vm["dit_core_fp8_fp32_islands"]
        adaln_full = vm["adaln_full_fp8"]
        te_full = vm["text_encoder_fp8"]
        prefetch_buf = vm["layerwise_prefetch_slot_fp8"]
        vdn_extra = ckpt.get("extra_vram_fp8_gib", 0.0)
    elif q in ("int8", "convrot_int8"):
        dit_core_full = vm["dit_core_int8"] + vm["dit_core_int8_scales_fp32"]
        adaln_full = vm["adaln_full_int8"]
        te_full = vm["text_encoder_int8"]
        prefetch_buf = vm["layerwise_prefetch_slot_fp8"]
        vdn_extra = ckpt.get("extra_vram_fp8_gib", 0.0)
    elif q == "nvfp4":
        dit_core_full = vm["dit_core_nvfp4"] + vm["dit_core_nvfp4_fp32_islands"]
        adaln_full = vm["adaln_full_nvfp4"]
        te_full = vm["text_encoder_nvfp4"]
        prefetch_buf = vm["layerwise_prefetch_slot_nvfp4"]
        vdn_extra = ckpt.get("extra_vram_fp8_gib", 0.0)
    else:
        raise ValueError(f"Unsupported quantization: {q}")

    dit_sharded = (dit_core_full + vdn_extra) / dit_shard
    resident_layers = offload["dit_resident_layers"]
    num_layers = baselines["model_architecture"]["num_layers"]
    if resident_layers < num_layers:
        dit_resident = dit_sharded * (resident_layers / float(num_layers)) + prefetch_buf
    else:
        dit_resident = dit_sharded

    if offload["adaln_online"]:
        adaln_resident = vm["adaln_online_cache"]
    else:
        adaln_resident = adaln_full / dit_shard

    if offload["te_layerwise_offload"]:
        te_resident = vm["text_encoder_layerwise_buf"]
    else:
        te_resident = te_full / te_shard

    if ckpt.get("uses_nvfp4_vae_decoder", False):
        video_vae_gib = vm["video_vae_decoder_nvfp4"] + vm["video_vae_encoder_fp32"]
    else:
        video_vae_gib = vm["video_vae_total"]
    vae_weights_gib = video_vae_gib + vm["audio_vae_fp32"]

    # 2. Dynamic activations & communication buffers per stage
    # Active concurrent DiT batch is >1 ONLY under vLLM step-execution co-batching.
    b_active = case.concurrency if case.concurrency_mode == "step_execution" else 1
    sp_degree = max(1, case.ulysses * case.ring * case.allgather_kv)
    n_local = wl["N_total"] / float(sp_degree)

    kib_to_gib = 1.0 / (1024.0 * 1024.0)
    dit_act_gib = vm["dit_activation_kib_per_tok"] * b_active * n_local * kib_to_gib
    comm_buf_gib = 0.0
    if case.ulysses > 1:
        comm_buf_gib += vm["ulysses_comm_buf_kib_per_tok"] * b_active * n_local * kib_to_gib
    if case.ring > 1:
        comm_buf_gib += vm["ring_comm_buf_kib_per_tok"] * b_active * n_local * kib_to_gib
    if case.allgather_kv > 1:
        comm_buf_gib += vm["allgather_kv_buf_kib_per_tok"] * b_active * n_local * kib_to_gib

    encode_act_gib = 1.50 * b_active
    denoise_act_gib = dit_act_gib + comm_buf_gib

    # Video VAE tiled decode + FP32 RGB concat buffer: 1.7 * 3 * F_aligned * H * W * 4 B
    rgb_concat_gib = (
        1.7 * 3.0 * wl["F_aligned"] * wl["height"] * wl["width"] * 4.0 / (1024.0 ** 3)
    )
    vae_act_gib = wl["vae_tiled_peak_gib"] + rgb_concat_gib

    # 3. Stage peak composition (O4 swaps whole modules; O0-O3 keep resident weights)
    if offload["module_cpu_offload"]:
        encode_stage = te_resident + encode_act_gib
        denoise_stage = dit_resident + adaln_resident + denoise_act_gib
        vae_stage = vae_weights_gib + vae_act_gib
        resident_weights_gib = max(te_resident, dit_resident + adaln_resident, vae_weights_gib)
    else:
        resident_weights_gib = dit_resident + adaln_resident + te_resident + vae_weights_gib
        encode_stage = resident_weights_gib + encode_act_gib
        denoise_stage = resident_weights_gib + denoise_act_gib
        vae_stage = resident_weights_gib + vae_act_gib

    stages = {
        "encode": encode_stage,
        "denoise": denoise_stage,
        "vae_decode": vae_stage,
    }
    dominant_stage = max(stages, key=lambda k: stages[k])
    peak_stage_gib = stages[dominant_stage]

    runtime_base = (
        vm["cuda_nccl_base_single_gpu_gib"]
        if case.total_gpus == 1
        else vm["cuda_nccl_base_multi_gpu_gib"]
    )
    frag = vm["allocator_fragmentation_factor"]
    estimated_peak = peak_stage_gib * frag + runtime_base
    usable = gpu["usable_vram_gib"]
    utilization = estimated_peak / usable

    if estimated_peak > usable:
        status = "OOM"
    elif utilization >= NEAR_OOM_UTILIZATION_THRESHOLD:
        status = "NEAR_OOM"
    else:
        status = "OK"

    return VramEstimate(
        resident_weights_gib=round(resident_weights_gib, 2),
        encode_stage_gib=round(encode_stage, 2),
        denoise_stage_gib=round(denoise_stage, 2),
        vae_stage_gib=round(vae_stage, 2),
        peak_stage_gib=round(peak_stage_gib, 2),
        runtime_base_gib=round(runtime_base, 2),
        estimated_peak_gib=round(estimated_peak, 2),
        usable_vram_gib=round(usable, 2),
        utilization=round(utilization, 4),
        status=status,
        dominant_stage=dominant_stage,
    )


# -----------------------------------------------------------------------------
# Hard Exclusion Rule Validator (Plan Section 4.2 + Section 2.4-2.6)
# -----------------------------------------------------------------------------
def validate_case(
    case: MatrixCase,
    baselines: Dict[str, Any],
    ckpt_by_id: Dict[str, Dict[str, Any]],
) -> ValidationResult:
    """Validate a single MatrixCase against all hard rules and estimate VRAM."""
    violations: List[RuleViolation] = []
    warnings: List[str] = []

    gpu = baselines["hardware_profiles"][case.gpu_id]
    sm_cc = gpu["sm_cc"]
    engine_cfg = baselines["engines"][case.engine]
    ckpt = ckpt_by_id[case.checkpoint_id]
    backend_meta = baselines["attention_backends"][case.attention_backend]
    offload = baselines["offload_profiles"][case.offload_profile]

    # R01: CFG parallel always rejected (MiniMax H3 is CFG-distilled, cfg_branches=1)
    if case.cfg_parallel > 1:
        violations.append(
            RuleViolation(
                "R01_CFG_PARALLEL",
                f"cfg_parallel={case.cfg_parallel} rejected: MiniMax H3 is CFG-distilled (guidance_scale=1.0, cfg_branches=1).",
            )
        )

    # R02: Deferred / disabled checkpoints
    if not ckpt.get("enabled", True):
        violations.append(
            RuleViolation(
                "R02_DEFERRED_CHECKPOINT",
                f"Checkpoint '{case.checkpoint_id}' is disabled/deferred ({ckpt.get('defer_reason', 'deferred')}).",
            )
        )

    # R03: Engine capability checks
    if case.engine != "spark_h3_standalone" and case.engine not in ckpt.get("engines", []):
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Checkpoint '{case.checkpoint_id}' does not support engine '{case.engine}' (supported: {ckpt.get('engines')}).",
            )
        )
    if backend_meta["engine"] != case.engine:
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Attention backend '{case.attention_backend}' belongs to '{backend_meta['engine']}', not '{case.engine}'.",
            )
        )
    if case.quantization not in engine_cfg["supported_quantizations"]:
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Engine '{case.engine}' does not support quantization '{case.quantization}'.",
            )
        )
    if case.cache_mode not in engine_cfg["supported_cache_modes"]:
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Engine '{case.engine}' does not support cache_mode '{case.cache_mode}'.",
            )
        )
    if case.concurrency_mode not in engine_cfg["supported_concurrency_modes"]:
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Engine '{case.engine}' does not support concurrency_mode '{case.concurrency_mode}'.",
            )
        )
    if case.allgather_kv > 1 and not engine_cfg["supports_allgather_kv"]:
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Engine '{case.engine}' does not support allgather_kv={case.allgather_kv}.",
            )
        )
    if case.ring > 1 and not engine_cfg["supports_ring_sp"]:
        violations.append(
            RuleViolation(
                "R03_ENGINE_CAPABILITY",
                f"Engine '{case.engine}' does not support ring={case.ring}.",
            )
        )
    if case.use_fsdp_or_hsdp:
        if case.engine == "sglang" and not engine_cfg["supports_fsdp"]:
            violations.append(RuleViolation("R03_ENGINE_CAPABILITY", "SGLang FSDP flag unavailable."))
        elif case.engine == "vllm_omni":
            if not engine_cfg["supports_hsdp"]:
                violations.append(RuleViolation("R03_ENGINE_CAPABILITY", "vLLM-Omni HSDP flag unavailable."))
            if case.tp > 1 or case.dp > 1:
                violations.append(
                    RuleViolation(
                        "R03_ENGINE_CAPABILITY",
                        f"vLLM-Omni HSDP is mutually exclusive with TP>1 or DP>1 (got tp={case.tp}, dp={case.dp}).",
                    )
                )
        elif not (engine_cfg["supports_fsdp"] or engine_cfg["supports_hsdp"]):
            violations.append(
                RuleViolation(
                    "R03_ENGINE_CAPABILITY",
                    f"Engine '{case.engine}' does not support FSDP/HSDP sharding.",
                )
            )

    # R04: Parallelism divisibility & world-size invariants
    if case.tp not in VALID_TP_VALUES or H3_NUM_HEADS % case.tp != 0:
        violations.append(
            RuleViolation(
                "R04_PARALLEL_DIVISIBILITY",
                f"tp={case.tp} invalid: must be in {VALID_TP_VALUES} and divide {H3_NUM_HEADS} heads.",
            )
        )
    elif case.ulysses < 1 or (H3_NUM_HEADS // case.tp) % case.ulysses != 0:
        violations.append(
            RuleViolation(
                "R04_PARALLEL_DIVISIBILITY",
                f"(56 // tp={case.tp})={H3_NUM_HEADS // case.tp} is not divisible by ulysses={case.ulysses}.",
            )
        )
    if case.engine == "sglang" and (case.tp * case.ulysses == 0 or 8 % (case.tp * case.ulysses) != 0):
        violations.append(
            RuleViolation(
                "R04_PARALLEL_DIVISIBILITY",
                f"SGLang requires 8 % (tp * ulysses) == 0 (got tp={case.tp}, ulysses={case.ulysses}).",
            )
        )
    if case.ring > 1 and case.allgather_kv > 1:
        violations.append(
            RuleViolation(
                "R04_PARALLEL_DIVISIBILITY",
                "ring > 1 and allgather_kv > 1 cannot be enabled simultaneously.",
            )
        )
    expected_world = case.dp * case.tp * case.ulysses * case.ring * case.allgather_kv * case.cfg_parallel
    if case.total_gpus != expected_world:
        violations.append(
            RuleViolation(
                "R04_PARALLEL_DIVISIBILITY",
                f"total_gpus={case.total_gpus} != dp*tp*ulysses*ring*allgather_kv*cfg={expected_world}.",
            )
        )

    # R05: B300 (sm_103) restrictions
    if sm_cc == "sm_103":
        if case.engine == "sglang" and case.attention_backend == "subblock_sparse_attn":
            violations.append(
                RuleViolation(
                    "R05_B300_SM103",
                    "B300 (sm_103) rejects SGLang subblock_sparse_attn.",
                )
            )
        if case.quantization in ("convrot_int8", "int8"):
            violations.append(
                RuleViolation(
                    "R05_B300_SM103",
                    f"B300 (sm_103) rejects {case.quantization} (minimal 0.15 POPS INT8 Tensor Core).",
                )
            )

    # R06: RTX PRO 6000 Blackwell (sm_120) restrictions
    if sm_cc == "sm_120":
        if backend_meta.get("is_trtllm", False):
            violations.append(
                RuleViolation(
                    "R06_PRO6000_SM120",
                    f"RTX PRO 6000 (sm_120) rejects TRTLLM_ATTN / skip_softmax backend '{case.attention_backend}'.",
                )
            )
        if backend_meta.get("is_fa4_subblock", False):
            violations.append(
                RuleViolation(
                    "R06_PRO6000_SM120",
                    "RTX PRO 6000 (sm_120) rejects FA4_SUBBLOCK.",
                )
            )
        if case.engine == "sglang" and case.attention_backend == "video_sparse_attn_h3":
            violations.append(
                RuleViolation(
                    "R06_PRO6000_SM120",
                    "RTX PRO 6000 (sm_120) rejects SGLang video_sparse_attn_h3 (use vLLM-Omni FASTVIDEO_VSA).",
                )
            )
        if case.interconnect == "nvlink":
            violations.append(
                RuleViolation(
                    "R06_PRO6000_SM120",
                    "RTX PRO 6000 (sm_120) has no NVLink; must use pcie_gen5 intra-node.",
                )
            )

    # R07: H800 / H20 Hopper (sm_90) restrictions
    if sm_cc == "sm_90":
        if case.quantization == "nvfp4" or ckpt.get("requires_blackwell", False):
            violations.append(
                RuleViolation(
                    "R07_HOPPER_SM90",
                    f"{case.gpu_id} (sm_90) rejects native NVFP4 / Blackwell-only checkpoint '{case.checkpoint_id}'.",
                )
            )
        if backend_meta.get("is_trtllm", False):
            violations.append(
                RuleViolation(
                    "R07_HOPPER_SM90",
                    f"{case.gpu_id} (sm_90) rejects TRTLLM_ATTN backend '{case.attention_backend}'.",
                )
            )

    # R08: Backend SM-specific restrictions (fp8_fa_sm120, Spark-H3 SM100 WIP)
    sm_only = backend_meta.get("sm_only")
    if sm_only and sm_cc not in sm_only:
        violations.append(
            RuleViolation(
                "R08_BACKEND_SM_ARCH",
                f"Backend '{case.attention_backend}' is restricted to {sm_only} (got {sm_cc}).",
            )
        )
    if backend_meta.get("is_spark_h3", False) and not gpu.get("supports_spark_h3", False):
        violations.append(
            RuleViolation(
                "R08_BACKEND_SM_ARCH",
                f"Spark-H3 SM100/SM103 kernel is WIP; excluded on {case.gpu_id} ({sm_cc}).",
            )
        )

    # R09: Ring > 1 or AllGather-KV > 1 rejects all sparse backends
    if (case.ring > 1 or case.allgather_kv > 1) and backend_meta["category"] != "dense":
        violations.append(
            RuleViolation(
                "R09_CROSS_NODE_SPARSE",
                f"ring={case.ring} / allgather_kv={case.allgather_kv} rejects sparse backend '{case.attention_backend}' (dense only).",
            )
        )

    # R10: vLLM-Omni + VDN rejects Ulysses > 1 and Ring > 1 (TP only)
    is_vdn = ckpt.get("checkpoint_family") == "vdn" or backend_meta.get("sparse_family") == "vdn"
    if case.engine == "vllm_omni" and is_vdn and (case.ulysses > 1 or case.ring > 1 or case.allgather_kv > 1):
        violations.append(
            RuleViolation(
                "R10_VLLM_VDN_SP",
                f"vLLM-Omni VDNH3_ATTN supports TP only; rejects ulysses={case.ulysses}, ring={case.ring}, allgather_kv={case.allgather_kv}.",
            )
        )

    # R11: Cache-DiT mutual exclusions
    if "cache_dit" in case.cache_mode:
        if ckpt.get("checkpoint_family") == "fasth3":
            violations.append(
                RuleViolation(
                    "R11_CACHE_DIT",
                    f"Cache-DiT rejects FastH3 checkpoint '{case.checkpoint_id}'.",
                )
            )
        if ckpt.get("checkpoint_family") == "vdn":
            violations.append(
                RuleViolation(
                    "R11_CACHE_DIT",
                    f"Cache-DiT rejects VDN-H3 checkpoint '{case.checkpoint_id}'.",
                )
            )
        if case.engine == "sglang" and case.use_fsdp_or_hsdp:
            violations.append(
                RuleViolation(
                    "R11_CACHE_DIT",
                    "Cache-DiT rejects SGLang --use-fsdp-inference.",
                )
            )
        if case.concurrency_mode == "step_execution":
            violations.append(
                RuleViolation(
                    "R11_CACHE_DIT",
                    "Cache-DiT rejects vLLM-Omni --step-execution.",
                )
            )

    # R12: vLLM step-execution co-batching constraints (Section 2.5)
    if case.concurrency_mode == "step_execution":
        if case.engine != "vllm_omni":
            violations.append(
                RuleViolation(
                    "R12_VLLM_STEP_EXECUTION",
                    f"step_execution is only supported on vllm_omni (got '{case.engine}').",
                )
            )
        if case.attention_backend != "FLASH_ATTN":
            violations.append(
                RuleViolation(
                    "R12_VLLM_STEP_EXECUTION",
                    f"vLLM --step-execution requires FLASH_ATTN (got '{case.attention_backend}').",
                )
            )
        if case.cache_mode != "none":
            violations.append(
                RuleViolation(
                    "R12_VLLM_STEP_EXECUTION",
                    f"vLLM --step-execution rejects step caching (got '{case.cache_mode}').",
                )
            )
        if offload.get("is_dlo", False):
            violations.append(
                RuleViolation(
                    "R12_VLLM_STEP_EXECUTION",
                    f"vLLM --step-execution rejects DLO offload profile '{case.offload_profile}'.",
                )
            )

    # R13: Checkpoint <-> Sparse Backend & NVFP4 pre-quantization alignment
    ckpt_sf = ckpt.get("sparse_family", "none")
    backend_sf = backend_meta.get("sparse_family", "none")
    if ckpt_sf != "none" and backend_sf != ckpt_sf:
        violations.append(
            RuleViolation(
                "R13_CHECKPOINT_BACKEND_MATCH",
                f"Post-train sparse checkpoint '{case.checkpoint_id}' (sparse_family={ckpt_sf}) requires matching backend, not '{case.attention_backend}'.",
            )
        )
    if backend_meta["category"] == "posttrain_sparse" and backend_sf != ckpt_sf:
        violations.append(
            RuleViolation(
                "R13_CHECKPOINT_BACKEND_MATCH",
                f"Post-train sparse backend '{case.attention_backend}' incompatible with checkpoint '{case.checkpoint_id}'.",
            )
        )
    if ckpt.get("weight_format") == "nvfp4_prequantized" and case.quantization != "nvfp4":
        violations.append(
            RuleViolation(
                "R13_CHECKPOINT_BACKEND_MATCH",
                f"Pre-quantized NVFP4 checkpoint '{case.checkpoint_id}' must run with quantization='nvfp4'.",
            )
        )
    if case.quantization == "nvfp4" and ckpt.get("weight_format") != "nvfp4_prequantized":
        violations.append(
            RuleViolation(
                "R13_CHECKPOINT_BACKEND_MATCH",
                f"quantization='nvfp4' requires a pre-quantized NVFP4 QAD checkpoint (got '{case.checkpoint_id}').",
            )
        )

    # R14: Interconnect sanity
    interconnect_cfg = baselines["interconnects"].get(case.interconnect)
    if interconnect_cfg is None:
        violations.append(
            RuleViolation("R14_INTERCONNECT", f"Unknown interconnect '{case.interconnect}'.")
        )
    else:
        if case.nnodes > 1 and interconnect_cfg["scope"] != "cross_node":
            violations.append(
                RuleViolation(
                    "R14_INTERCONNECT",
                    f"Multi-node (nnodes={case.nnodes}) requires cross_node RDMA interconnect (got '{case.interconnect}').",
                )
            )
        if case.nnodes == 1 and case.total_gpus > 1:
            if interconnect_cfg["scope"] != "intra_node":
                violations.append(
                    RuleViolation(
                        "R14_INTERCONNECT",
                        f"Single-node config cannot use cross_node interconnect '{case.interconnect}'.",
                    )
                )
            elif case.interconnect != gpu["intra_node_interconnect"]:
                violations.append(
                    RuleViolation(
                        "R14_INTERCONNECT",
                        f"{case.gpu_id} uses intra-node '{gpu['intra_node_interconnect']}', not '{case.interconnect}'.",
                    )
                )

    # Advisory warning: vLLM-Omni multi-node H3 is officially marked unverified
    if case.engine == "vllm_omni" and case.nnodes > 1:
        warnings.append("ADVISORY_VLLM_MULTINODE: vLLM-Omni cross-node H3 is officially marked unverified.")

    # VRAM estimation & OOM flagging
    vram = estimate_vram(case, baselines, ckpt)
    oom_violation: Optional[RuleViolation] = None
    if vram.status == "OOM":
        oom_violation = RuleViolation(
            "OOM_VRAM",
            (
                f"Estimated peak {vram.estimated_peak_gib:.2f} GiB ({vram.dominant_stage}) "
                f"exceeds {case.gpu_id} usable {vram.usable_vram_gib:.2f} GiB."
            ),
        )
    elif vram.status == "NEAR_OOM":
        warnings.append(
            f"NEAR_OOM: {vram.estimated_peak_gib:.2f}/{vram.usable_vram_gib:.2f} GiB "
            f"({vram.utilization * 100:.1f}%, dominant={vram.dominant_stage})."
        )

    executable = (len(violations) == 0) and (oom_violation is None)
    return ValidationResult(
        case=case,
        executable=executable,
        rule_violations=violations,
        oom_violation=oom_violation,
        warnings=warnings,
        vram=vram,
    )


# -----------------------------------------------------------------------------
# Matrix Expansion Across Tracks 0-4
# -----------------------------------------------------------------------------
def _make_case(
    *,
    track_id: str,
    gpu_id: str,
    checkpoint_id: str,
    engine: str,
    topology_id: str,
    topo: Dict[str, Any],
    interconnect: str,
    quantization: str,
    offload_profile: str,
    attention_backend: str,
    cache_mode: str,
    workload_id: str,
    concurrency: int = 1,
    concurrency_mode: str = "fifo",
    sweep_axis: str = "core",
) -> MatrixCase:
    return MatrixCase(
        track_id=track_id,
        gpu_id=gpu_id,
        checkpoint_id=checkpoint_id,
        engine=engine,
        topology_id=topology_id,
        total_gpus=topo["total_gpus"],
        nnodes=topo["nnodes"],
        dp=topo["dp"],
        tp=topo["tp"],
        ulysses=topo["ulysses"],
        ring=topo["ring"],
        allgather_kv=topo["allgather_kv"],
        use_fsdp_or_hsdp=topo["use_fsdp_or_hsdp"],
        cfg_parallel=topo["cfg_parallel"],
        interconnect=interconnect,
        quantization=quantization,
        offload_profile=offload_profile,
        attention_backend=attention_backend,
        cache_mode=cache_mode,
        workload_id=workload_id,
        concurrency=concurrency,
        concurrency_mode=concurrency_mode,
        sweep_axis=sweep_axis,
    )


def _default_dense_backend(engine: str) -> str:
    return "fa" if engine == "sglang" else "FLASH_ATTN"


def _interconnect_for_topology(
    gpu: Dict[str, Any],
    topo: Dict[str, Any],
    cross_node_default: str = "rdma_400g_8rail",
) -> str:
    if topo["nnodes"] > 1:
        return cross_node_default
    return gpu["intra_node_interconnect"]


def expand_track_cases(
    track_id: str,
    gpu_id: str,
    baselines: Dict[str, Any],
    ckpt_by_id: Dict[str, Dict[str, Any]],
    group_by_id: Dict[str, str],
) -> List[MatrixCase]:
    """Expand candidate MatrixCases for one (track_id, gpu_id) pair prior to pruning."""
    gpu = baselines["hardware_profiles"][gpu_id]
    topos = baselines["parallel_topologies"]
    tcfg = baselines["tracks"][track_id]
    cases: List[MatrixCase] = []

    if track_id == "track0_dense_baseline":
        cross_ic = tcfg.get("cross_node_interconnect", "rdma_400g_8rail")
        for ckpt_id in tcfg["checkpoint_ids"]:
            for engine in tcfg["engines"]:
                backend = _default_dense_backend(engine)
                for q in tcfg["quantizations"]:
                    for offload in tcfg["offload_profiles"]:
                        for cache in tcfg["cache_modes"]:
                            # Primary workload across all topologies
                            for topo_id in tcfg["primary_topologies"]:
                                topo = topos[topo_id]
                                cases.append(
                                    _make_case(
                                        track_id=track_id,
                                        gpu_id=gpu_id,
                                        checkpoint_id=ckpt_id,
                                        engine=engine,
                                        topology_id=topo_id,
                                        topo=topo,
                                        interconnect=_interconnect_for_topology(gpu, topo, cross_ic),
                                        quantization=q,
                                        offload_profile=offload,
                                        attention_backend=backend,
                                        cache_mode=cache,
                                        workload_id=tcfg["primary_workload"],
                                        concurrency=tcfg["concurrency"],
                                        concurrency_mode=tcfg["concurrency_mode"],
                                    )
                                )
                            # Secondary longer-video workloads
                            for wl_id in tcfg["secondary_workloads"]:
                                for topo_id in tcfg["secondary_topologies"]:
                                    topo = topos[topo_id]
                                    cases.append(
                                        _make_case(
                                            track_id=track_id,
                                            gpu_id=gpu_id,
                                            checkpoint_id=ckpt_id,
                                            engine=engine,
                                            topology_id=topo_id,
                                            topo=topo,
                                            interconnect=_interconnect_for_topology(gpu, topo, cross_ic),
                                            quantization=q,
                                            offload_profile=offload,
                                            attention_backend=backend,
                                            cache_mode=cache,
                                            workload_id=wl_id,
                                            concurrency=tcfg["concurrency"],
                                            concurrency_mode=tcfg["concurrency_mode"],
                                        )
                                    )

    elif track_id == "track1_memory_offload_quant":
        bf16_only = set(tcfg.get("bf16_only_offloads", []))
        for ckpt_id in tcfg["checkpoint_ids"]:
            for engine in tcfg["engines"]:
                backend = _default_dense_backend(engine)
                for q in tcfg["quantizations"]:
                    for offload in tcfg["offload_profiles"]:
                        if offload in bf16_only and q != "bf16":
                            continue
                        for topo_id in tcfg["topologies"]:
                            topo = topos[topo_id]
                            for wl_id in tcfg["workloads"]:
                                for cache in tcfg["cache_modes"]:
                                    cases.append(
                                        _make_case(
                                            track_id=track_id,
                                            gpu_id=gpu_id,
                                            checkpoint_id=ckpt_id,
                                            engine=engine,
                                            topology_id=topo_id,
                                            topo=topo,
                                            interconnect=_interconnect_for_topology(gpu, topo),
                                            quantization=q,
                                            offload_profile=offload,
                                            attention_backend=backend,
                                            cache_mode=cache,
                                            workload_id=wl_id,
                                            concurrency=tcfg["concurrency"],
                                            concurrency_mode=tcfg["concurrency_mode"],
                                        )
                                    )

    elif track_id == "track2_training_free_sparse_cache":
        for ckpt_id in tcfg["checkpoint_ids"]:
            for engine, backends in tcfg["engine_backends"].items():
                topo_id = (
                    tcfg["standalone_topology"]
                    if engine == "spark_h3_standalone"
                    else tcfg["topology"]
                )
                topo = topos[topo_id]
                cache_list = ["none"] if engine == "spark_h3_standalone" else tcfg["cache_modes"]
                for backend in backends:
                    for cache in cache_list:
                        for wl_id in tcfg["workloads"]:
                            for q in tcfg["quantizations"]:
                                for offload in tcfg["offload_profiles"]:
                                    cases.append(
                                        _make_case(
                                            track_id=track_id,
                                            gpu_id=gpu_id,
                                            checkpoint_id=ckpt_id,
                                            engine=engine,
                                            topology_id=topo_id,
                                            topo=topo,
                                            interconnect=_interconnect_for_topology(gpu, topo),
                                            quantization=q,
                                            offload_profile=offload,
                                            attention_backend=backend,
                                            cache_mode=cache,
                                            workload_id=wl_id,
                                            concurrency=tcfg["concurrency"],
                                            concurrency_mode=tcfg["concurrency_mode"],
                                        )
                                    )

    elif track_id == "track3_distill_posttrain_sparse":
        target_groups = set(tcfg["checkpoint_groups"])
        selected_ckpts = [
            cid for cid, grp in group_by_id.items() if grp in target_groups
        ]
        for ckpt_id in selected_ckpts:
            ckpt = ckpt_by_id[ckpt_id]
            sf = ckpt.get("sparse_family", "none")
            if ckpt.get("weight_format") == "nvfp4_prequantized":
                quants = ["nvfp4"]
            elif ckpt_id == "vdn_8s_dmd":
                quants = ["bf16"] + list(tcfg.get("vdn_dmd_extra_quantizations", []))
            else:
                quants = ["bf16"]

            topo_ids = tcfg["vdn_topologies"] if sf == "vdn" else [tcfg["default_topology"]]
            # Evaluate 15s sparse-scaling workload on post-train sparse checkpoints + 4-step dense control
            workloads = list(tcfg["primary_workloads"])
            if sf != "none" or ckpt_id == "fasth3_4s_dense":
                workloads.extend(tcfg.get("sparse_scaling_workloads", []))

            for engine in tcfg["engines"]:
                if sf == "fasth3":
                    backend = "video_sparse_attn_h3" if engine == "sglang" else "FASTVIDEO_VSA"
                elif sf == "vdn":
                    backend = "vdn_hybrid_attn" if engine == "sglang" else "VDNH3_ATTN"
                else:
                    backend = _default_dense_backend(engine)

                for q in quants:
                    for topo_id in topo_ids:
                        topo = topos[topo_id]
                        for wl_id in workloads:
                            for offload in tcfg["offload_profiles"]:
                                for cache in tcfg["cache_modes"]:
                                    cases.append(
                                        _make_case(
                                            track_id=track_id,
                                            gpu_id=gpu_id,
                                            checkpoint_id=ckpt_id,
                                            engine=engine,
                                            topology_id=topo_id,
                                            topo=topo,
                                            interconnect=_interconnect_for_topology(gpu, topo),
                                            quantization=q,
                                            offload_profile=offload,
                                            attention_backend=backend,
                                            cache_mode=cache,
                                            workload_id=wl_id,
                                            concurrency=tcfg["concurrency"],
                                            concurrency_mode=tcfg["concurrency_mode"],
                                        )
                                    )

    elif track_id == "track4_curve_sweeps":
        rep_configs = tcfg["representative_configs"]
        cs = tcfg["concurrency_sweep"]
        ws = tcfg["workload_sweep"]
        ss = tcfg["scaling_interconnect_sweep"]

        for rep in rep_configs:
            # 1a. FIFO concurrency sweep
            fifo_topo_id = cs["fifo_topology"]
            fifo_topo = topos[fifo_topo_id]
            for c_lvl in cs["fifo_levels"]:
                cases.append(
                    _make_case(
                        track_id=track_id,
                        gpu_id=gpu_id,
                        checkpoint_id=rep["checkpoint_id"],
                        engine=rep["engine"],
                        topology_id=fifo_topo_id,
                        topo=fifo_topo,
                        interconnect=_interconnect_for_topology(gpu, fifo_topo),
                        quantization=rep["quantization"],
                        offload_profile=rep["offload_profile"],
                        attention_backend=rep["attention_backend"],
                        cache_mode=rep["cache_mode"],
                        workload_id=cs["workload"],
                        concurrency=c_lvl,
                        concurrency_mode="fifo",
                        sweep_axis="concurrency_fifo",
                    )
                )

            # 1b. DP multi-replica sweep (fixed 8-GPU pool partitioned by DP)
            for c_key, dp_topo_id in cs["dp_replica_map"].items():
                c_lvl = int(c_key)
                dp_topo = topos[dp_topo_id]
                cases.append(
                    _make_case(
                        track_id=track_id,
                        gpu_id=gpu_id,
                        checkpoint_id=rep["checkpoint_id"],
                        engine=rep["engine"],
                        topology_id=dp_topo_id,
                        topo=dp_topo,
                        interconnect=_interconnect_for_topology(gpu, dp_topo),
                        quantization=rep["quantization"],
                        offload_profile=rep["offload_profile"],
                        attention_backend=rep["attention_backend"],
                        cache_mode=rep["cache_mode"],
                        workload_id=cs["workload"],
                        concurrency=c_lvl,
                        concurrency_mode="dp_replica",
                        sweep_axis="concurrency_dp",
                    )
                )

            # 1c. vLLM step-execution co-batching sweep
            se_topo_id = cs["step_execution_topology"]
            se_topo = topos[se_topo_id]
            for c_lvl in cs["step_execution_levels"]:
                cases.append(
                    _make_case(
                        track_id=track_id,
                        gpu_id=gpu_id,
                        checkpoint_id=rep["checkpoint_id"],
                        engine=rep["engine"],
                        topology_id=se_topo_id,
                        topo=se_topo,
                        interconnect=_interconnect_for_topology(gpu, se_topo),
                        quantization=rep["quantization"],
                        offload_profile=rep["offload_profile"],
                        attention_backend=rep["attention_backend"],
                        cache_mode=rep["cache_mode"],
                        workload_id=cs["workload"],
                        concurrency=c_lvl,
                        concurrency_mode="step_execution",
                        sweep_axis="concurrency_step_exec",
                    )
                )

            # 2. Video size sweep (480p 5s .. 2K 5s)
            ws_topo_id = ws["topology"]
            ws_topo = topos[ws_topo_id]
            for wl_id in ws["workloads"]:
                cases.append(
                    _make_case(
                        track_id=track_id,
                        gpu_id=gpu_id,
                        checkpoint_id=rep["checkpoint_id"],
                        engine=rep["engine"],
                        topology_id=ws_topo_id,
                        topo=ws_topo,
                        interconnect=_interconnect_for_topology(gpu, ws_topo),
                        quantization=rep["quantization"],
                        offload_profile=rep["offload_profile"],
                        attention_backend=rep["attention_backend"],
                        cache_mode=rep["cache_mode"],
                        workload_id=wl_id,
                        concurrency=1,
                        concurrency_mode="fifo",
                        sweep_axis="workload_size",
                    )
                )

            # 3a. Intra-node GPU count scaling (2, 4, 8)
            for topo_id in ss["intra_node_topologies"]:
                topo = topos[topo_id]
                cases.append(
                    _make_case(
                        track_id=track_id,
                        gpu_id=gpu_id,
                        checkpoint_id=rep["checkpoint_id"],
                        engine=rep["engine"],
                        topology_id=topo_id,
                        topo=topo,
                        interconnect=_interconnect_for_topology(gpu, topo),
                        quantization=rep["quantization"],
                        offload_profile=rep["offload_profile"],
                        attention_backend=rep["attention_backend"],
                        cache_mode=rep["cache_mode"],
                        workload_id=ss["workload"],
                        concurrency=1,
                        concurrency_mode="fifo",
                        sweep_axis="scaling_intra",
                    )
                )

            # 3b. Cross-node 16-GPU RDMA scaling (8-rail vs shared NIC)
            for topo_id in ss["cross_node_topologies"]:
                topo = topos[topo_id]
                for rdma_ic in ss["cross_node_interconnects"]:
                    cases.append(
                        _make_case(
                            track_id=track_id,
                            gpu_id=gpu_id,
                            checkpoint_id=rep["checkpoint_id"],
                            engine=rep["engine"],
                            topology_id=topo_id,
                            topo=topo,
                            interconnect=rdma_ic,
                            quantization=rep["quantization"],
                            offload_profile=rep["offload_profile"],
                            attention_backend=rep["attention_backend"],
                            cache_mode=rep["cache_mode"],
                            workload_id=ss["workload"],
                            concurrency=1,
                            concurrency_mode="fifo",
                            sweep_axis="scaling_cross_node",
                        )
                    )
    else:
        raise ValueError(f"Unknown track_id: {track_id}")

    return cases


# -----------------------------------------------------------------------------
# Built-In Rule & Empirical Anchor Self-Tests (Section 4.2 + Section 5.3)
# -----------------------------------------------------------------------------
def run_rule_self_tests(
    baselines: Dict[str, Any],
    ckpt_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[int, List[str]]:
    """Assert every Section 4.2 exclusion rule and empirical VRAM anchor behaves as specified."""
    failures: List[str] = []
    checks_run = 0
    topos = baselines["parallel_topologies"]

    def make(**overrides: Any) -> MatrixCase:
        topo_id = overrides.pop("topology_id", "g4_tp1_u4")
        topo = dict(topos[topo_id]) if topo_id in topos else {
            "total_gpus": 4,
            "nnodes": 1,
            "dp": 1,
            "tp": 1,
            "ulysses": 4,
            "ring": 1,
            "allgather_kv": 1,
            "use_fsdp_or_hsdp": False,
            "cfg_parallel": 1,
        }
        for key in ("total_gpus", "nnodes", "dp", "tp", "ulysses", "ring", "allgather_kv", "use_fsdp_or_hsdp", "cfg_parallel"):
            if key in overrides:
                topo[key] = overrides.pop(key)
        gpu_id = overrides.pop("gpu_id", "b200_180g")
        gpu = baselines["hardware_profiles"][gpu_id]
        ic = overrides.pop("interconnect", _interconnect_for_topology(gpu, topo))
        defaults: Dict[str, Any] = {
            "track_id": "self_test",
            "gpu_id": gpu_id,
            "checkpoint_id": "h3_base",
            "engine": "sglang",
            "topology_id": topo_id,
            "interconnect": ic,
            "quantization": "bf16",
            "offload_profile": "O0",
            "attention_backend": "fa",
            "cache_mode": "none",
            "workload_id": "768p_5s",
            "concurrency": 1,
            "concurrency_mode": "fifo",
        }
        defaults.update(overrides)
        return _make_case(topo=topo, **defaults)

    def expect_reject(label: str, case: MatrixCase, expected_code: str) -> None:
        nonlocal checks_run
        checks_run += 1
        res = validate_case(case, baselines, ckpt_by_id)
        codes = [v.code for v in res.rule_violations]
        if res.oom_violation is not None:
            codes.append(res.oom_violation.code)
        if expected_code not in codes:
            failures.append(f"Self-test '{label}' failed: expected {expected_code}, got {codes}")

    def expect_pass(label: str, case: MatrixCase) -> ValidationResult:
        nonlocal checks_run
        checks_run += 1
        res = validate_case(case, baselines, ckpt_by_id)
        if not res.executable:
            codes = [v.code for v in res.rule_violations]
            if res.oom_violation:
                codes.append(res.oom_violation.code)
            failures.append(f"Self-test '{label}' unexpectedly failed with {codes}")
        return res

    # Section 4.2 Rule 1: B300 (sm_103) rejects SGLang subblock_sparse_attn & convrot_int8
    expect_reject("B300+subblock", make(gpu_id="b300_288g", engine="sglang", attention_backend="subblock_sparse_attn"), "R05_B300_SM103")
    expect_reject("B300+convrot_int8", make(gpu_id="b300_288g", engine="sglang", quantization="convrot_int8"), "R05_B300_SM103")

    # Section 4.2 Rule 2: Pro 6000 (sm_120) rejects TRTLLM, FA4 SubBlock, SGLang VSA-H3, NVLink
    expect_reject("Pro6000+TRTLLM", make(gpu_id="rtx_pro_6000_server_96g", engine="vllm_omni", attention_backend="TRTLLM_ATTN"), "R06_PRO6000_SM120")
    expect_reject("Pro6000+skip_softmax", make(gpu_id="rtx_pro_6000_server_96g", engine="sglang", attention_backend="trtllm_skip_softmax"), "R06_PRO6000_SM120")
    expect_reject("Pro6000+FA4_SUBBLOCK", make(gpu_id="rtx_pro_6000_server_96g", engine="vllm_omni", attention_backend="FA4_SUBBLOCK"), "R06_PRO6000_SM120")
    expect_reject("Pro6000+SGLang_VSA", make(gpu_id="rtx_pro_6000_server_96g", engine="sglang", checkpoint_id="fasth3_8s_v2", attention_backend="video_sparse_attn_h3"), "R06_PRO6000_SM120")
    expect_reject("Pro6000+nvlink", make(gpu_id="rtx_pro_6000_server_96g", interconnect="nvlink"), "R06_PRO6000_SM120")
    expect_pass("Pro6000+vLLM_FASTVIDEO_VSA", make(gpu_id="rtx_pro_6000_server_96g", engine="vllm_omni", checkpoint_id="fasth3_8s_v2", attention_backend="FASTVIDEO_VSA"))

    # Section 4.2 Rule 3: H800 / H20 (sm_90) rejects native nvfp4 & TRTLLM_ATTN
    expect_reject("H800+nvfp4", make(gpu_id="h800_80g", checkpoint_id="fasth3_8s_v2_nvfp4_qad", quantization="nvfp4", attention_backend="video_sparse_attn_h3"), "R07_HOPPER_SM90")
    expect_reject("H20+TRTLLM", make(gpu_id="h20_96g", engine="vllm_omni", attention_backend="TRTLLM_ATTN"), "R07_HOPPER_SM90")

    # Section 2.4 Parallel divisibility rules
    expect_reject("TP_not_in_1248", make(topology_id="custom", total_gpus=7, tp=7, ulysses=1), "R04_PARALLEL_DIVISIBILITY")
    expect_reject("SGLang_8_mod_tp_u", make(topology_id="custom", engine="sglang", total_gpus=16, tp=4, ulysses=4), "R04_PARALLEL_DIVISIBILITY")
    expect_reject("56_div_tp_mod_u", make(topology_id="custom", engine="vllm_omni", attention_backend="FLASH_ATTN", total_gpus=8, tp=2, ulysses=3), "R04_PARALLEL_DIVISIBILITY")

    # Section 4.2 Rule 4: Ring > 1 or AllGather-KV > 1 rejects all sparse backends
    expect_reject("Ring+sparse", make(topology_id="g16_u8_ring2", attention_backend="sol_attn"), "R09_CROSS_NODE_SPARSE")
    expect_reject("AGKV+sparse", make(topology_id="g16_u8_agkv2", engine="vllm_omni", attention_backend="TRTLLM_SKIP_SOFTMAX"), "R09_CROSS_NODE_SPARSE")

    # Section 4.2 Rule 5: vLLM-Omni + VDN rejects Ulysses > 1 and Ring > 1
    expect_reject("vLLM+VDN+U4", make(engine="vllm_omni", checkpoint_id="vdn_8s_dmd", attention_backend="VDNH3_ATTN", topology_id="g4_tp1_u4"), "R10_VLLM_VDN_SP")
    expect_reject("vLLM+VDN+Ring2", make(engine="vllm_omni", checkpoint_id="vdn_8s_dmd", attention_backend="VDNH3_ATTN", topology_id="g16_u8_ring2"), "R10_VLLM_VDN_SP")
    expect_pass("vLLM+VDN+TP4", make(engine="vllm_omni", checkpoint_id="vdn_8s_dmd", attention_backend="VDNH3_ATTN", topology_id="g4_tp4_u1"))

    # Section 4.2 Rule 6: Cache-DiT rejects FastH3, VDN, FSDP, and vLLM step_execution
    expect_reject("CacheDiT+FastH3", make(checkpoint_id="fasth3_4s_dense", cache_mode="cache_dit_conservative"), "R11_CACHE_DIT")
    expect_reject("CacheDiT+VDN", make(checkpoint_id="vdn_50s", attention_backend="vdn_hybrid_attn", cache_mode="cache_dit_conservative"), "R11_CACHE_DIT")
    expect_reject("CacheDiT+FSDP", make(topology_id="g4_sharded_u4", cache_mode="cache_dit_conservative"), "R11_CACHE_DIT")
    expect_reject("CacheDiT+step_exec", make(engine="vllm_omni", attention_backend="FLASH_ATTN", cache_mode="cache_dit_conservative", concurrency=2, concurrency_mode="step_execution"), "R11_CACHE_DIT")

    # Section 2.2: cfg_parallel > 1 always rejected
    expect_reject("CFG_parallel_2", make(topology_id="custom", total_gpus=8, tp=1, ulysses=4, cfg_parallel=2), "R01_CFG_PARALLEL")

    # Deferred checkpoints rejected
    expect_reject("Deferred_TurboSLA", make(checkpoint_id="lightx2v_turbo_sla_4s"), "R02_DEFERRED_CHECKPOINT")

    # Section 4.2 Rule 7 & Empirical VRAM Anchors
    expect_reject("1xH800_BF16_O0_OOM", make(gpu_id="h800_80g", topology_id="g1_tp1_u1", offload_profile="O0"), "OOM_VRAM")
    expect_pass("1xH800_FP8_O0_fits", make(gpu_id="h800_80g", topology_id="g1_tp1_u1", quantization="fp8", offload_profile="O0"))
    expect_pass("1xH800_BF16_O1_fits", make(gpu_id="h800_80g", topology_id="g1_tp1_u1", offload_profile="O1"))
    expect_pass("1xH20_3e_BF16_O0_fits", make(gpu_id="h20_3e_141g", topology_id="g1_tp1_u1", offload_profile="O0"))
    h20_anchor = expect_pass("4xH20_96G_O0_raw_edge", make(gpu_id="h20_96g", topology_id="g4_tp1_u4", offload_profile="O0_raw"))
    checks_run += 1
    if h20_anchor.vram and not (93.0 <= h20_anchor.vram.estimated_peak_gib <= 97.5):
        failures.append(
            f"Empirical anchor 4xH20-96G O0_raw drifted: got {h20_anchor.vram.estimated_peak_gib:.2f} GiB (expected ~94.5-96.1 GiB)"
        )

    return checks_run, failures


# -----------------------------------------------------------------------------
# CLI Rendering & JSON Export
# -----------------------------------------------------------------------------
def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], right_align_from: int = 1) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cols: Sequence[str]) -> str:
        parts = []
        for i, c in enumerate(cols):
            if i >= right_align_from:
                parts.append(c.rjust(widths[i]))
            else:
                parts.append(c.ljust(widths[i]))
        return "| " + " | ".join(parts) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    lines = [fmt_row(headers), sep]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and prune the MiniMax H3 Step 0 benchmark configuration matrix."
    )
    parser.add_argument(
        "--gpu",
        action="append",
        help="Filter to specific GPU profile ID(s) (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--track",
        action="append",
        help="Filter to specific track ID(s) (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary instead of ASCII tables.",
    )
    parser.add_argument(
        "--include-cases",
        action="store_true",
        help="With --json, include full per-case validation & VRAM breakdown.",
    )
    parser.add_argument(
        "--show-pruned",
        action="store_true",
        help="Show detailed breakdown of pruned rule counts and OOM/near-OOM warnings.",
    )
    return parser.parse_args(argv)


def _expand_csv_filter(raw: Optional[List[str]], valid_keys: Sequence[str], kind: str) -> List[str]:
    if not raw:
        return list(valid_keys)
    requested: List[str] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                requested.append(tok)
    unknown = [k for k in requested if k not in valid_keys]
    if unknown:
        raise SystemExit(f"Unknown {kind}(s): {unknown}. Valid choices: {list(valid_keys)}")
    # Preserve canonical order
    return [k for k in valid_keys if k in set(requested)]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    baselines = load_yaml_file(BASELINES_PATH)
    checkpoints_doc = load_yaml_file(CHECKPOINTS_PATH)
    ckpt_by_id, group_by_id = index_checkpoints(checkpoints_doc)

    # Step 1: Manifest integrity checks
    integrity_errors = verify_manifest_integrity(baselines, checkpoints_doc)
    if integrity_errors:
        print("MANIFEST INTEGRITY FAILED:", file=sys.stderr)
        for err in integrity_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    # Step 2: Built-in Section 4.2 rule & empirical anchor self-tests
    self_test_count, self_test_failures = run_rule_self_tests(baselines, ckpt_by_id)
    if self_test_failures:
        print("RULE SELF-TESTS FAILED:", file=sys.stderr)
        for fail in self_test_failures:
            print(f"  - {fail}", file=sys.stderr)
        return 1

    all_gpus = list(baselines["hardware_profiles"].keys())
    all_tracks = list(baselines["tracks"].keys())
    selected_gpus = _expand_csv_filter(args.gpu, all_gpus, "gpu")
    selected_tracks = _expand_csv_filter(args.track, all_tracks, "track")

    # Step 3: Expand & validate selected matrix
    results_by_gpu_track: Dict[Tuple[str, str], List[ValidationResult]] = defaultdict(list)
    rule_prune_counts: Counter[str] = Counter()
    all_results: List[ValidationResult] = []

    for gpu_id in selected_gpus:
        for track_id in selected_tracks:
            candidates = expand_track_cases(track_id, gpu_id, baselines, ckpt_by_id, group_by_id)
            for case in candidates:
                res = validate_case(case, baselines, ckpt_by_id)
                results_by_gpu_track[(gpu_id, track_id)].append(res)
                all_results.append(res)
                for v in res.rule_violations:
                    rule_prune_counts[v.code] += 1
                if res.oom_violation is not None and not res.rule_violations:
                    rule_prune_counts[res.oom_violation.code] += 1

    # Step 4: Aggregate statistics
    per_gpu_summary: Dict[str, Dict[str, Any]] = {}
    per_track_totals: Dict[str, Dict[str, int]] = {
        tid: {"candidates": 0, "rule_pruned": 0, "oom_pruned": 0, "executable": 0, "near_oom_warn": 0}
        for tid in selected_tracks
    }
    grand = {"candidates": 0, "rule_pruned": 0, "oom_pruned": 0, "executable": 0, "near_oom_warn": 0}

    for gpu_id in selected_gpus:
        gpu_entry: Dict[str, Any] = {
            "sm_cc": baselines["hardware_profiles"][gpu_id]["sm_cc"],
            "usable_vram_gib": baselines["hardware_profiles"][gpu_id]["usable_vram_gib"],
            "tracks": {},
            "totals": {"candidates": 0, "rule_pruned": 0, "oom_pruned": 0, "executable": 0, "near_oom_warn": 0},
        }
        for track_id in selected_tracks:
            bucket = results_by_gpu_track[(gpu_id, track_id)]
            c_tot = len(bucket)
            c_rule = sum(1 for r in bucket if r.rule_violations)
            c_oom = sum(1 for r in bucket if not r.rule_violations and r.oom_violation is not None)
            c_exec = sum(1 for r in bucket if r.executable)
            c_near = sum(1 for r in bucket if r.executable and r.vram and r.vram.status == "NEAR_OOM")
            gpu_entry["tracks"][track_id] = {
                "candidates": c_tot,
                "rule_pruned": c_rule,
                "oom_pruned": c_oom,
                "executable": c_exec,
                "near_oom_warn": c_near,
            }
            for k, val in (
                ("candidates", c_tot),
                ("rule_pruned", c_rule),
                ("oom_pruned", c_oom),
                ("executable", c_exec),
                ("near_oom_warn", c_near),
            ):
                gpu_entry["totals"][k] += val
                per_track_totals[track_id][k] += val
                grand[k] += val
        per_gpu_summary[gpu_id] = gpu_entry

    if args.json:
        payload: Dict[str, Any] = {
            "status": "PASS",
            "manifest_integrity": "PASS",
            "rule_self_tests": "PASS",
            "active_submodules": [s["id"] for s in baselines["submodules"] if s.get("enabled")],
            "deferred_submodules": [s["id"] for s in baselines["deferred_submodules"]],
            "active_checkpoints": sum(1 for c in ckpt_by_id.values() if c.get("enabled", True)),
            "deferred_checkpoints": sum(1 for c in ckpt_by_id.values() if not c.get("enabled", True)),
            "grand_totals": grand,
            "per_gpu": per_gpu_summary,
            "per_track": per_track_totals,
            "prune_counts_by_rule": dict(sorted(rule_prune_counts.items())),
        }
        if args.include_cases:
            payload["cases"] = [
                {
                    "case": asdict(r.case),
                    "executable": r.executable,
                    "rule_violations": [asdict(v) for v in r.rule_violations],
                    "oom_violation": asdict(r.oom_violation) if r.oom_violation else None,
                    "warnings": r.warnings,
                    "vram": asdict(r.vram) if r.vram else None,
                }
                for r in all_results
            ]
        print(json.dumps(payload, indent=2))
        return 0

    # Human-readable summary output
    active_ckpts = sum(1 for c in ckpt_by_id.values() if c.get("enabled", True))
    deferred_ckpts = sum(1 for c in ckpt_by_id.values() if not c.get("enabled", True))
    print("MiniMax H3 Step 0 Configuration Matrix Validator")
    print("=" * 72)
    print(f"Manifest Integrity : PASS (8 active submodules, 2 deferred; {active_ckpts} active / {deferred_ckpts} deferred checkpoints)")
    print(f"Section 4.2 Rules  : PASS (all {self_test_count} negative/positive rule & VRAM anchor self-tests verified)")
    print()

    # Table 1: Executable Cases by GPU x Track
    short_track_labels = {
        "track0_dense_baseline": "T0:Dense",
        "track1_memory_offload_quant": "T1:Mem/Q",
        "track2_training_free_sparse_cache": "T2:TF-Sp",
        "track3_distill_posttrain_sparse": "T3:Distill",
        "track4_curve_sweeps": "T4:Curves",
    }
    headers = ["GPU Profile", "SM", "GiB"] + [short_track_labels.get(t, t) for t in selected_tracks] + [
        "Exec",
        "RulePrn",
        "OOMPrn",
        "NearOOM",
    ]
    rows: List[List[str]] = []
    for gpu_id in selected_gpus:
        g = per_gpu_summary[gpu_id]
        row = [gpu_id, g["sm_cc"], f"{g['usable_vram_gib']:.1f}"]
        for tid in selected_tracks:
            row.append(str(g["tracks"][tid]["executable"]))
        tot = g["totals"]
        row.extend([str(tot["executable"]), str(tot["rule_pruned"]), str(tot["oom_pruned"]), str(tot["near_oom_warn"])])
        rows.append(row)

    total_row = ["TOTAL", "-", "-"]
    for tid in selected_tracks:
        total_row.append(str(per_track_totals[tid]["executable"]))
    total_row.extend([str(grand["executable"]), str(grand["rule_pruned"]), str(grand["oom_pruned"]), str(grand["near_oom_warn"])])
    rows.append(total_row)

    print("Executable Case Counts (GPU x Track)")
    print(_format_table(headers, rows, right_align_from=2))
    print()

    # Table 2: Per-Track Summary
    t_headers = ["Track ID", "Priority", "Candidates", "Rule-Pruned", "OOM-Pruned", "Executable", "Near-OOM"]
    t_rows: List[List[str]] = []
    for tid in selected_tracks:
        st = per_track_totals[tid]
        t_rows.append([
            tid,
            baselines["tracks"][tid]["priority"],
            str(st["candidates"]),
            str(st["rule_pruned"]),
            str(st["oom_pruned"]),
            str(st["executable"]),
            str(st["near_oom_warn"]),
        ])
    t_rows.append([
        "ALL TRACKS",
        "-",
        str(grand["candidates"]),
        str(grand["rule_pruned"]),
        str(grand["oom_pruned"]),
        str(grand["executable"]),
        str(grand["near_oom_warn"]),
    ])
    print("Per-Track Pruning Summary")
    print(_format_table(t_headers, t_rows, right_align_from=2))

    # Rule pruning breakdown
    print()
    print("Pruning Breakdown by Rule Code (a single pruned case may trigger multiple rules):")
    for code, cnt in sorted(rule_prune_counts.items()):
        print(f"  - {code:<30s}: {cnt}")

    if args.show_pruned:
        print()
        print("Representative OOM-Pruned Cases (rule-valid, exceeded usable VRAM):")
        oom_cases = [r for r in all_results if not r.rule_violations and r.oom_violation is not None]
        for r in oom_cases[:20]:
            c = r.case
            assert r.vram is not None
            print(
                f"  - [{c.gpu_id}] {c.track_id} | {c.engine} {c.checkpoint_id} {c.topology_id} "
                f"{c.quantization} {c.offload_profile} {c.workload_id} C={c.concurrency}({c.concurrency_mode}) "
                f"-> {r.vram.estimated_peak_gib:.2f}/{r.vram.usable_vram_gib:.2f} GiB ({r.vram.dominant_stage})"
            )
        if len(oom_cases) > 20:
            print(f"  ... ({len(oom_cases) - 20} more OOM-pruned cases; use --json --include-cases for full list)")

        print()
        print("Near-OOM Warning Cases (>= 92% usable VRAM):")
        near_cases = [r for r in all_results if r.executable and r.vram and r.vram.status == "NEAR_OOM"]
        for r in near_cases[:20]:
            c = r.case
            assert r.vram is not None
            print(
                f"  - [{c.gpu_id}] {c.track_id} | {c.engine} {c.checkpoint_id} {c.topology_id} "
                f"{c.quantization} {c.offload_profile} {c.workload_id} C={c.concurrency}({c.concurrency_mode}) "
                f"-> {r.vram.estimated_peak_gib:.2f}/{r.vram.usable_vram_gib:.2f} GiB ({r.vram.utilization*100:.1f}%)"
            )
        if len(near_cases) > 20:
            print(f"  ... ({len(near_cases) - 20} more Near-OOM cases)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
