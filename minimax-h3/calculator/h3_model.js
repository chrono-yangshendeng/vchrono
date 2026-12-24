/**
 * MiniMax H3 Analytical Physics, VRAM, Performance & Compatibility Model
 *
 * Dependency-free ES module compatible with both Node.js ESM (`import`) and
 * browser inline `<script>` embedding (`globalThis.H3Calc`).
 *
 * Source of truth:
 *   - minimax-h3/docs/serving-benchmark-plan.md (v1.0, 2026-12-24)
 *   - minimax-h3/configs/baselines.yaml & checkpoints.yaml
 *   - minimax-h3/docs/architecture-and-operator-analysis.md
 *
 * All VRAM figures are strictly in binary GiB (1 GiB = 1024^3 bytes).
 */

export const ARCH_CONSTANTS = Object.freeze({
  num_layers: 50,
  hidden_size: 5376,          // D
  num_attention_heads: 56,    // 56 = 8 * 7
  head_dim: 128,
  attention_inner_dim: 7168,  // A = 56 * 128
  ffn_intermediate_size: 14336, // F (SwiGLU: gate, up, down)
  audio_patch_output_dim: 32,
  packed_sequence_alignment: 64,
  video_fps: 24,
  video_spatial_compression: 32,
  video_temporal_aligned_stride: 17,
  video_temporal_aligned_offset: 5,
  video_temporal_latent_stride: 5,
  video_temporal_latent_offset: 2,
  audio_tokens_per_sec_per_channel: 40,
  audio_channels: 2,
  default_prompt_tokens: 256,
  cfg_branches: 1,
  guidance_scale: 1.0,
  // Exact byte-level static weight constants in binary GiB
  weights_gib: Object.freeze({
    dit_core_bf16: 37.50,
    dit_core_fp8: 18.73,
    dit_core_fp8_fp32_islands: 1.00,
    dit_core_int8: 18.73,
    dit_core_int8_scales_fp32: 1.20,
    dit_core_nvfp4: 10.54,
    dit_core_nvfp4_fp32_islands: 1.00,
    adaln_bf16: 24.23,
    adaln_fp8: 12.12,
    adaln_int8: 12.12,
    adaln_nvfp4: 6.80,
    adaln_online_cache: 0.80,
    // Pruned 50L Qwen3-VL-32B (+ViT = 47.97 GiB; text-only T2VA = 46.40 GiB)
    text_encoder_vit_bf16: 47.97,
    text_encoder_t2va_bf16: 46.40,
    text_encoder_fp8: 23.98,
    text_encoder_layerwise_buf: 2.00,
    video_vae_decoder_bf16: 4.51,
    video_vae_decoder_nvfp4: 2.40,
    video_vae_encoder_fp32: 0.67,
    video_vae_total_bf16: 5.19,
    audio_vae_fp32: 0.56,
    vdn_extra_bf16: 4.30,
    vdn_extra_fp8: 2.20,
    vdn_extra_int8: 2.30,
    vdn_extra_nvfp4: 1.30,
    layerwise_prefetch_slot_bf16: 2.00,
    layerwise_prefetch_slot_fp8: 1.15,
    layerwise_prefetch_slot_int8: 1.15,
    layerwise_prefetch_slot_nvfp4: 0.75,
  }),
  // Activation & communication buffer constants (KiB / token)
  buffers_kib_per_tok: Object.freeze({
    dit_activation: 115.5,
    ulysses_comm: 84.0,
    ring_comm: 56.0,
    allgather_kv_comm: 84.0,
    tp_allreduce_workspace: 32.0,
  }),
});

export const GPUS = Object.freeze({
  h800_80g: Object.freeze({
    id: 'h800_80g',
    name: 'NVIDIA H800 SXM (80 GB)',
    short_name: 'H800 80G',
    family: 'H800',
    arch: 'Hopper',
    sm_cc: 'sm_90',
    sm_numeric: 90,
    mfu_profile: 'sm_90_full',
    advertised_gb: 80,
    usable_gib: 79.65,
    mem_type: 'HBM3',
    mem_bw_tb_s: 3.35,
    tflops_bf16: 989.5,
    tflops_fp8: 1979.0,
    tflops_fp4: 0,
    tops_int8: 1979.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: true,
    nvlink_gen: 'nvlink_gen4_h800',
    intra_uni_gb_s: 200.0,
    intra_bi_gb_s: 400.0,
    pcie_h2d_gb_s: 50.0,
    tdp_w: 700,
    is_blackwell: false,
    supports_nvfp4: false,
    supports_trtllm_attn: false,
    supports_int8_tc: true,
    supports_spark_h3: true,
  }),
  h20_96g: Object.freeze({
    id: 'h20_96g',
    name: 'NVIDIA H20 SXM (96 GB)',
    short_name: 'H20 96G',
    family: 'H20',
    arch: 'Hopper',
    sm_cc: 'sm_90',
    sm_numeric: 90,
    mfu_profile: 'sm_90_h20',
    advertised_gb: 96,
    usable_gib: 95.58,
    mem_type: 'HBM3',
    mem_bw_tb_s: 4.00,
    tflops_bf16: 148.0,
    tflops_fp8: 296.0,
    tflops_fp4: 0,
    tops_int8: 296.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: true,
    nvlink_gen: 'nvlink_gen4_full',
    intra_uni_gb_s: 450.0,
    intra_bi_gb_s: 900.0,
    pcie_h2d_gb_s: 50.0,
    tdp_w: 400,
    is_blackwell: false,
    supports_nvfp4: false,
    supports_trtllm_attn: false,
    supports_int8_tc: true,
    supports_spark_h3: true,
  }),
  h20_3e_141g: Object.freeze({
    id: 'h20_3e_141g',
    name: 'NVIDIA H20-3e SXM (141 GB)',
    short_name: 'H20-3e 141G',
    family: 'H20',
    arch: 'Hopper',
    sm_cc: 'sm_90',
    sm_numeric: 90,
    mfu_profile: 'sm_90_h20',
    advertised_gb: 141,
    usable_gib: 140.40,
    mem_type: 'HBM3e',
    mem_bw_tb_s: 4.80,
    tflops_bf16: 148.0,
    tflops_fp8: 296.0,
    tflops_fp4: 0,
    tops_int8: 296.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: true,
    nvlink_gen: 'nvlink_gen4_full',
    intra_uni_gb_s: 450.0,
    intra_bi_gb_s: 900.0,
    pcie_h2d_gb_s: 50.0,
    tdp_w: 400,
    is_blackwell: false,
    supports_nvfp4: false,
    supports_trtllm_attn: false,
    supports_int8_tc: true,
    supports_spark_h3: true,
  }),
  pro6000_server_96g: Object.freeze({
    id: 'pro6000_server_96g',
    name: 'NVIDIA RTX PRO 6000 Blackwell Server (96 GB)',
    short_name: 'PRO 6000 Server',
    family: 'RTX_PRO_6000',
    arch: 'Blackwell',
    sm_cc: 'sm_120',
    sm_numeric: 120,
    mfu_profile: 'sm_120',
    advertised_gb: 96,
    usable_gib: 95.59,
    mem_type: 'GDDR7',
    mem_bw_tb_s: 1.60,
    tflops_bf16: 468.0,
    tflops_fp8: 936.0,
    tflops_fp4: 1871.0,
    tops_int8: 936.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: false,
    nvlink_gen: null,
    intra_uni_gb_s: 64.0,
    intra_bi_gb_s: 128.0,
    pcie_switch_eff_gb_s: 52.0,
    pcie_cross_root_eff_gb_s: 30.0,
    pcie_h2d_gb_s: 50.0,
    tdp_w: 600,
    is_blackwell: true,
    supports_nvfp4: true,
    supports_trtllm_attn: false,
    supports_int8_tc: true,
    supports_spark_h3: true,
  }),
  pro6000_ws_96g: Object.freeze({
    id: 'pro6000_ws_96g',
    name: 'NVIDIA RTX PRO 6000 Blackwell Workstation (96 GB)',
    short_name: 'PRO 6000 WS',
    family: 'RTX_PRO_6000',
    arch: 'Blackwell',
    sm_cc: 'sm_120',
    sm_numeric: 120,
    mfu_profile: 'sm_120',
    advertised_gb: 96,
    usable_gib: 95.59,
    mem_type: 'GDDR7',
    mem_bw_tb_s: 1.79,
    tflops_bf16: 504.0,
    tflops_fp8: 1008.0,
    tflops_fp4: 2015.0,
    tops_int8: 1008.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: false,
    nvlink_gen: null,
    intra_uni_gb_s: 64.0,
    intra_bi_gb_s: 128.0,
    pcie_switch_eff_gb_s: 52.0,
    pcie_cross_root_eff_gb_s: 30.0,
    pcie_h2d_gb_s: 50.0,
    tdp_w: 600,
    is_blackwell: true,
    supports_nvfp4: true,
    supports_trtllm_attn: false,
    supports_int8_tc: true,
    supports_spark_h3: true,
  }),
  b200_180g: Object.freeze({
    id: 'b200_180g',
    name: 'NVIDIA B200 SXM (180 GB)',
    short_name: 'B200 180G',
    family: 'B200',
    arch: 'Blackwell',
    sm_cc: 'sm_100',
    sm_numeric: 100,
    mfu_profile: 'sm_100',
    advertised_gb: 180,
    usable_gib: 179.06,
    mem_type: 'HBM3e',
    mem_bw_tb_s: 8.00,
    tflops_bf16: 2250.0,
    tflops_fp8: 4500.0,
    tflops_fp4: 9000.0,
    tops_int8: 4500.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: true,
    nvlink_gen: 'nvlink_gen5',
    intra_uni_gb_s: 900.0,
    intra_bi_gb_s: 1800.0,
    pcie_h2d_gb_s: 55.0,
    tdp_w: 1000,
    is_blackwell: true,
    supports_nvfp4: true,
    supports_trtllm_attn: true,
    supports_int8_tc: true,
    supports_spark_h3: false,
  }),
  gb200_185g: Object.freeze({
    id: 'gb200_185g',
    name: 'NVIDIA GB200 Grace Blackwell (185 GiB, NVLink-C2C)',
    short_name: 'GB200 185G',
    family: 'GB200',
    arch: 'Grace Blackwell',
    sm_cc: 'sm_100',
    sm_numeric: 100,
    mfu_profile: 'sm_100',
    advertised_gb: 189,
    usable_gib: 185.03,
    mem_type: 'HBM3e',
    mem_bw_tb_s: 8.00,
    tflops_bf16: 2420.0,
    tflops_fp8: 4840.0,
    tflops_fp4: 9680.0,
    tops_int8: 4840.0,
    softmax_ex2_mult: 1.0,
    has_nvlink: true,
    nvlink_gen: 'nvlink_gen5',
    intra_uni_gb_s: 900.0,
    intra_bi_gb_s: 1800.0,
    pcie_h2d_gb_s: 450.0, // Grace NVLink-C2C (900 GB/s bidir / 450 GB/s unidir)
    tdp_w: 1200,
    is_blackwell: true,
    supports_nvfp4: true,
    supports_trtllm_attn: true,
    supports_int8_tc: true,
    supports_spark_h3: false,
  }),
  b300_288g: Object.freeze({
    id: 'b300_288g',
    name: 'NVIDIA B300 SXM (288 GB, Blackwell Ultra)',
    short_name: 'B300 288G',
    family: 'B300',
    arch: 'Blackwell Ultra',
    sm_cc: 'sm_103',
    sm_numeric: 103,
    mfu_profile: 'sm_103',
    advertised_gb: 288,
    usable_gib: 268.59,
    mem_type: 'HBM3e',
    mem_bw_tb_s: 8.00,
    tflops_bf16: 2250.0,
    tflops_fp8: 4500.0,
    tflops_fp4: 13500.0,
    tops_int8: 150.0,
    softmax_ex2_mult: 2.0,
    has_nvlink: true,
    nvlink_gen: 'nvlink_gen5',
    intra_uni_gb_s: 900.0,
    intra_bi_gb_s: 1800.0,
    pcie_h2d_gb_s: 55.0,
    tdp_w: 1100,
    is_blackwell: true,
    supports_nvfp4: true,
    supports_trtllm_attn: true,
    supports_int8_tc: false,
    supports_spark_h3: false,
  }),
});

// Reference-only Hopper SKUs used to faithfully verify SGLang/InferenceX H100 & H200 public anchors
export const REFERENCE_GPUS = Object.freeze({
  h100_80g: Object.freeze({
    ...GPUS.h800_80g,
    id: 'h100_80g',
    name: 'NVIDIA H100 SXM (80 GB) [Anchor Reference]',
    short_name: 'H100 80G',
    family: 'H100',
    nvlink_gen: 'nvlink_gen4_full',
    intra_uni_gb_s: 450.0,
    intra_bi_gb_s: 900.0,
  }),
  h200_141g: Object.freeze({
    ...GPUS.h800_80g,
    id: 'h200_141g',
    name: 'NVIDIA H200 SXM (141 GB) [Anchor Reference]',
    short_name: 'H200 141G',
    family: 'H200',
    advertised_gb: 141,
    usable_gib: 140.40,
    mem_type: 'HBM3e',
    mem_bw_tb_s: 4.80,
    nvlink_gen: 'nvlink_gen4_full',
    intra_uni_gb_s: 450.0,
    intra_bi_gb_s: 900.0,
  }),
});

const GPU_ALIASES = Object.freeze({
  rtx_pro_6000_server_96g: 'pro6000_server_96g',
  rtx_pro_6000_ws_96g: 'pro6000_ws_96g',
});

export function getGpu(gpuId) {
  const canonical = GPU_ALIASES[gpuId] || gpuId;
  return GPUS[canonical] || REFERENCE_GPUS[canonical] || null;
}

export const INTERCONNECTS = Object.freeze({
  intra_nvlink: Object.freeze({
    id: 'intra_nvlink',
    name: 'Intra-Node NVLink (auto-adapts; PCIe Gen5 on PRO 6000)',
    scope: 'intra_node',
    auto_adapt_pcie_on_no_nvlink: true,
    pcie_topologies: Object.freeze({
      switch: Object.freeze({ label: 'PCIe Gen5 Switch (Same Root)', eff_uni_gb_s: 52.0 }),
      cross_root: Object.freeze({ label: 'PCIe Gen5 Cross-Root Complex', eff_uni_gb_s: 30.0 }),
    }),
  }),
  rdma_400g_8rail: Object.freeze({
    id: 'rdma_400g_8rail',
    name: '400Gbps RDMA 8-Rail (IB NDR / RoCEv2, 1 NIC/GPU)',
    scope: 'cross_node',
    nics_per_node: 8,
    line_uni_gb_s_per_nic: 50.0,
    eff_uni_gb_s_per_nic: 44.0,
    eff_per_gpu_uni_gb_s: 44.0,
    node_eff_uni_gb_s: 352.0,
  }),
  rdma_400g_shared: Object.freeze({
    id: 'rdma_400g_shared',
    name: '400Gbps RDMA Shared NICs (1-2 NICs / 8-GPU Node)',
    scope: 'cross_node',
    nics_per_node: 2,
    line_uni_gb_s_per_nic: 50.0,
    eff_uni_gb_s_per_nic: 44.0,
    eff_per_gpu_uni_gb_s: 11.0,
    node_eff_uni_gb_s: 88.0,
  }),
});

export const MODELS = Object.freeze({
  h3_base: Object.freeze({
    id: 'h3_base',
    name: 'MiniMax H3 Official Base (49 NFE)',
    group: 'official_base',
    hf_repo: 'MiniMaxAI/MiniMax-H3',
    hf_revision: '42ed227ee7df40d41602854ae760620d6eb651fe',
    nfe: 49,
    family: 'base',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0,
    extra_vram_fp8_gib: 0,
    extra_vram_int8_gib: 0,
    extra_vram_nvfp4_gib: 0,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA', 'Ref2VA'],
    engines: ['sglang', 'vllm_omni', 'spark_h3_standalone'],
    lora_repo: null,
    subfolder: null,
  }),
  fasth3_v1_4s_dense: Object.freeze({
    id: 'fasth3_v1_4s_dense',
    name: 'FastH3 v1 4-Step Dense',
    group: 'pure_distill',
    hf_repo: 'FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree',
    hf_revision: 'main',
    nfe: 4,
    family: 'fasth3',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'fasth3_dense',
    extra_vram_bf16_gib: 0,
    extra_vram_fp8_gib: 0,
    extra_vram_int8_gib: 0,
    extra_vram_nvfp4_gib: 0,
    skips_video_vae: false,
    modalities: ['T2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
    subfolder: null,
  }),
  fasth3_v1_4s_vsa: Object.freeze({
    id: 'fasth3_v1_4s_vsa',
    name: 'FastH3 v1 4-Step VSA-64 (90% Sparse)',
    group: 'distill_sparse',
    hf_repo: 'FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree',
    hf_revision: 'main',
    nfe: 4,
    family: 'fasth3',
    default_attention: 'vsa_h3',
    required_attention: 'vsa_h3',
    vsa_sparsity: 0.90,
    vsa_block_size: 64,
    sparse_family: 'fasth3',
    extra_vram_bf16_gib: 0,
    extra_vram_fp8_gib: 0,
    extra_vram_int8_gib: 0,
    extra_vram_nvfp4_gib: 0,
    skips_video_vae: false,
    modalities: ['T2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
    subfolder: null,
  }),
  fasth3_v2_8s_vsa: Object.freeze({
    id: 'fasth3_v2_8s_vsa',
    name: 'FastH3 v2 8-Step VSA-64 (80% Sparse)',
    group: 'distill_sparse',
    hf_repo: 'FastVideo/FastVideo-FastH3-8-Step-V2',
    nvfp4_hf_repo: 'FastVideo/FastH3-QAD-v2',
    hf_revision: 'main',
    nfe: 8,
    family: 'fasth3',
    default_attention: 'vsa_h3',
    required_attention: 'vsa_h3',
    vsa_sparsity: 0.80,
    vsa_block_size: 64,
    sparse_family: 'fasth3',
    extra_vram_bf16_gib: 0,
    extra_vram_fp8_gib: 0,
    extra_vram_int8_gib: 0,
    extra_vram_nvfp4_gib: 0,
    skips_video_vae: false,
    modalities: ['T2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
    subfolder: null,
  }),
  fasth3_omni_8s_vsa: Object.freeze({
    id: 'fasth3_omni_8s_vsa',
    name: 'FastH3-Omni 8-Step VSA-128 (90% Sparse, Ref2VA)',
    group: 'distill_sparse',
    hf_repo: 'FastVideo/FastVideo-FastH3-Omni-8-Step-V1',
    nvfp4_hf_repo: 'FastVideo/FastH3-Omni-NVFP4-QAD',
    nvfp4_vae_repo: 'FastVideo/FastH3-NVFP4-VAE-Decoder',
    hf_revision: 'main',
    nfe: 8,
    family: 'fasth3',
    default_attention: 'vsa_h3',
    required_attention: 'vsa_h3',
    vsa_sparsity: 0.90,
    vsa_block_size: 128,
    sparse_family: 'fasth3',
    extra_vram_bf16_gib: 0,
    extra_vram_fp8_gib: 0,
    extra_vram_int8_gib: 0,
    extra_vram_nvfp4_gib: 0,
    skips_video_vae: false,
    supports_nvfp4_vae: true,
    modalities: ['Ref2VA', 'T2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
    subfolder: null,
  }),
  vdn_50s: Object.freeze({
    id: 'vdn_50s',
    name: 'VDN-H3 49-Step Pure Hybrid Window+DeltaNet',
    group: 'posttrain_sparse',
    hf_repo: 'OpenVDN/vdn-minimax-h3',
    hf_revision: 'main',
    subfolder: 'stage-b-step-2000',
    nfe: 49,
    family: 'vdn',
    default_attention: 'vdn_hybrid',
    required_attention: 'vdn_hybrid',
    sparse_family: 'vdn',
    extra_vram_bf16_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_bf16,
    extra_vram_fp8_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_bf16, // DeltaNet recurrent branch stays BF16 under MXFP8
    extra_vram_int8_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_int8,
    extra_vram_nvfp4_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_nvfp4,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
  }),
  vdn_8s: Object.freeze({
    id: 'vdn_8s',
    name: 'VDN-H3 8-Step DMD Hybrid Window+DeltaNet',
    group: 'distill_sparse',
    hf_repo: 'OpenVDN/vdn-minimax-h3',
    hf_revision: 'main',
    subfolder: 'stage-dmd-step-250',
    nfe: 8,
    family: 'vdn',
    default_attention: 'vdn_hybrid',
    required_attention: 'vdn_hybrid',
    sparse_family: 'vdn',
    extra_vram_bf16_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_bf16,
    extra_vram_fp8_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_bf16, // DeltaNet recurrent branch stays BF16 under MXFP8
    extra_vram_int8_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_int8,
    extra_vram_nvfp4_gib: ARCH_CONSTANTS.weights_gib.vdn_extra_nvfp4,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
  }),
  lightx2v_turbo_4s: Object.freeze({
    id: 'lightx2v_turbo_4s',
    name: 'LightX2V Turbo 4-Step Dense LoRA',
    group: 'pure_distill',
    hf_repo: 'MiniMaxAI/MiniMax-H3',
    hf_revision: '42ed227ee7df40d41602854ae760620d6eb651fe',
    lora_repo: 'lightx2v/Minimax-h3-Turbo',
    nfe: 4,
    family: 'lora_distill',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0.4,
    extra_vram_fp8_gib: 0.4,
    extra_vram_int8_gib: 0.4,
    extra_vram_nvfp4_gib: 0.4,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA', 'Ref2VA'],
    engines: ['sglang', 'vllm_omni'],
    subfolder: null,
  }),
  lightx2v_turbo_8s: Object.freeze({
    id: 'lightx2v_turbo_8s',
    name: 'LightX2V Turbo 8-Step Dense LoRA',
    group: 'pure_distill',
    hf_repo: 'MiniMaxAI/MiniMax-H3',
    hf_revision: '42ed227ee7df40d41602854ae760620d6eb651fe',
    lora_repo: 'lightx2v/Minimax-h3-Turbo',
    nfe: 8,
    family: 'lora_distill',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0.4,
    extra_vram_fp8_gib: 0.4,
    extra_vram_int8_gib: 0.4,
    extra_vram_nvfp4_gib: 0.4,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA', 'Ref2VA'],
    engines: ['sglang', 'vllm_omni'],
    subfolder: null,
  }),
  pai_pdd_8s: Object.freeze({
    id: 'pai_pdd_8s',
    name: 'Alibaba PAI PDD 8-Step Acc-LoRA',
    group: 'pure_distill',
    hf_repo: 'MiniMaxAI/MiniMax-H3',
    hf_revision: '42ed227ee7df40d41602854ae760620d6eb651fe',
    lora_repo: 'alibaba-pai/MiniMax-H3-Acc-LoRAs',
    nfe: 8,
    family: 'lora_distill',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0.4,
    extra_vram_fp8_gib: 0.4,
    extra_vram_int8_gib: 0.4,
    extra_vram_nvfp4_gib: 0.4,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA', 'Ref2VA'],
    engines: ['sglang', 'vllm_omni'],
    subfolder: null,
  }),
  pi_h3_2s: Object.freeze({
    id: 'pi_h3_2s',
    name: 'Lakonik pi-H3 2-Step (DWD Pixel Head, skips Video VAE)',
    group: 'pure_distill',
    hf_repo: 'Lakonik/pi-H3',
    hf_revision: 'main',
    nfe: 2,
    family: 'pi_h3',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0.6,
    extra_vram_fp8_gib: 0.6,
    extra_vram_int8_gib: 0.6,
    extra_vram_nvfp4_gib: 0.6,
    skips_video_vae: true,
    modalities: ['T2VA', 'FL2VA'],
    engines: ['sglang'],
    lora_repo: null,
    subfolder: null,
  }),
  pi_h3_4s: Object.freeze({
    id: 'pi_h3_4s',
    name: 'Lakonik pi-H3 4-Step (DWD Pixel Head, skips Video VAE)',
    group: 'pure_distill',
    hf_repo: 'Lakonik/pi-H3',
    hf_revision: 'main',
    nfe: 4,
    family: 'pi_h3',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0.6,
    extra_vram_fp8_gib: 0.6,
    extra_vram_int8_gib: 0.6,
    extra_vram_nvfp4_gib: 0.6,
    skips_video_vae: true,
    modalities: ['T2VA', 'FL2VA'],
    engines: ['sglang'],
    lora_repo: null,
    subfolder: null,
  }),
  pika_flex_6s: Object.freeze({
    id: 'pika_flex_6s',
    name: 'Pika-H3-Flex 6-Step Dense',
    group: 'pure_distill',
    hf_repo: 'Pika-Labs/Pika-H3-Flex',
    hf_revision: 'main',
    nfe: 6,
    family: 'pika',
    default_attention: 'dense',
    required_attention: null,
    sparse_family: 'none',
    extra_vram_bf16_gib: 0,
    extra_vram_fp8_gib: 0,
    extra_vram_int8_gib: 0,
    extra_vram_nvfp4_gib: 0,
    skips_video_vae: false,
    modalities: ['T2VA', 'FL2VA', 'Ref2VA'],
    engines: ['sglang', 'vllm_omni'],
    lora_repo: null,
    subfolder: null,
  }),
});

export const ATTENTION_BACKENDS = Object.freeze({
  dense: Object.freeze({
    id: 'dense',
    name: 'Dense (FA3 / FA4 / cuDNN / TRTLLM)',
    category: 'dense',
    is_sparse: false,
    attn_compute_factor: 1.0,
    routing_overhead_ms_per_layer_per_step: 0.0,
    sglang_flag: '--attention-backend fa',
    vllm_flag: '--diffusion-attention-backend FLASH_ATTN',
  }),
  subblock_75: Object.freeze({
    id: 'subblock_75',
    name: 'SubBlock Sparse (75% sparsity)',
    category: 'training_free_sparse',
    is_sparse: true,
    sparsity: 0.75,
    attn_compute_factor: 0.36,
    routing_overhead_ms_per_layer_per_step: 0.16,
    sglang_flag: "--attention-backend subblock_sparse_attn --attention-backend-config '{\"sparsity\":0.75}'",
    vllm_flag: "--diffusion-attention-backend FA4_SUBBLOCK --diffusion-attention-config '{\"sparsity\":0.75}'",
  }),
  subblock_80: Object.freeze({
    id: 'subblock_80',
    name: 'SubBlock Sparse (80% sparsity)',
    category: 'training_free_sparse',
    is_sparse: true,
    sparsity: 0.80,
    attn_compute_factor: 0.30,
    routing_overhead_ms_per_layer_per_step: 0.16,
    sglang_flag: "--attention-backend subblock_sparse_attn --attention-backend-config '{\"sparsity\":0.80}'",
    vllm_flag: "--diffusion-attention-backend FA4_SUBBLOCK --diffusion-attention-config '{\"sparsity\":0.80}'",
  }),
  sol_attn: Object.freeze({
    id: 'sol_attn',
    name: 'Sol-Attn (tau=1.0, Training-Free)',
    category: 'training_free_sparse',
    is_sparse: true,
    sparsity: 0.72,
    attn_compute_factor: 0.42,
    routing_overhead_ms_per_layer_per_step: 0.12,
    sglang_flag: "--attention-backend sol_attn --attention-backend-config '{\"tau\":1.0}'",
    vllm_flag: null,
  }),
  sage_sol: Object.freeze({
    id: 'sage_sol',
    name: 'Sage -> Sol-Attn (FP8/INT8 Pre + Sol)',
    category: 'training_free_sparse',
    is_sparse: true,
    sparsity: 0.72,
    attn_compute_factor: 0.30,
    routing_overhead_ms_per_layer_per_step: 0.14,
    sglang_flag: "--attention-backend sol_attn --attention-backend-config '{\"tau\":1.0,\"pre_backend\":\"sage\"}'",
    vllm_flag: null,
  }),
  trtllm_skip_softmax: Object.freeze({
    id: 'trtllm_skip_softmax',
    name: 'TRTLLM Skip-Softmax (Blackwell SM100/103)',
    category: 'training_free_sparse',
    is_sparse: true,
    is_trtllm: true,
    sparsity: 0.65,
    attn_compute_factor: 0.88, // Calibrated on GB200-E: vLLM +3-7%, SGLang slower due to non-pipelined Ulysses
    routing_overhead_ms_per_layer_per_step: 0.08,
    sglang_flag: "--attention-backend trtllm_skip_softmax --attention-backend-config '{\"skip_softmax_params\":{\"threshold_scale_factor\":0.05,\"min_keep_ratio\":0.97}}'",
    vllm_flag: "--diffusion-attention-backend TRTLLM_ATTN --diffusion-attention-config '{\"skip_softmax_threshold_scale\":0.05,\"min_keep_ratio\":0.97}'",
  }),
  trtllm_sage_skip: Object.freeze({
    id: 'trtllm_sage_skip',
    name: 'TRTLLM Skip-Softmax + SAGE FP8 (Blackwell SM100/103)',
    category: 'training_free_sparse',
    is_sparse: true,
    is_trtllm: true,
    sparsity: 0.65,
    attn_compute_factor: 0.32,
    routing_overhead_ms_per_layer_per_step: 0.06,
    sglang_flag: "--attention-backend trtllm_skip_softmax --attention-backend-config '{\"skip_softmax_params\":{\"threshold_scale_factor\":0.05,\"min_keep_ratio\":0.97},\"sage_fp8\":true}'",
    vllm_flag: "--diffusion-attention-backend TRTLLM_ATTN --diffusion-attention-config '{\"skip_softmax_threshold_scale\":0.05,\"min_keep_ratio\":0.97,\"sage_fp8\":true}'",
  }),
  cube_sparse: Object.freeze({
    id: 'cube_sparse',
    name: 'Cube Sparse Attention (4x4x4 Cube Top-K)',
    category: 'training_free_sparse',
    is_sparse: true,
    sparsity: 0.75,
    attn_compute_factor: 0.46,
    routing_overhead_ms_per_layer_per_step: 0.45,
    sglang_flag: '--attention-backend cube_sparse_attn',
    vllm_flag: null,
  }),
  spark_h3_20: Object.freeze({
    id: 'spark_h3_20',
    name: 'Spark-H3 (20% Density, Standalone SM90/SM120)',
    category: 'training_free_sparse',
    is_sparse: true,
    is_spark_h3: true,
    sparsity: 0.80,
    attn_compute_factor: 0.31,
    routing_overhead_ms_per_layer_per_step: 0.18,
    sglang_flag: null,
    vllm_flag: null,
    standalone_flag: '--sparse-density 0.20',
  }),
  vsa_h3: Object.freeze({
    id: 'vsa_h3',
    name: 'VSA-H3 (FastH3 Video Sparse Attention)',
    category: 'posttrain_sparse',
    is_sparse: true,
    sparse_family: 'fasth3',
    sparsity: 0.90,
    attn_compute_factor: 0.27, // adjusted dynamically by model vsa_sparsity (80% vs 90%)
    routing_overhead_ms_per_layer_per_step: 14.5, // VSA-64 pooling + top-k + Triton block mask construction
    sglang_flag: '--attention-backend video_sparse_attn_h3',
    vllm_flag: '--diffusion-attention-backend FASTVIDEO_VSA',
  }),
  vdn_hybrid: Object.freeze({
    id: 'vdn_hybrid',
    name: 'VDN Hybrid (Sliding Window + Linear DeltaNet)',
    category: 'posttrain_sparse',
    is_sparse: true,
    sparse_family: 'vdn',
    is_linear_complexity: true,
    window_tokens_equiv: 24500, // O(N * W_eff) sliding window + chunkwise FLA DeltaNet effective compute
    routing_overhead_ms_per_layer_per_step: 0.90,
    sglang_flag: '--attention-backend vdn_hybrid_attn',
    vllm_flag: '--diffusion-attention-backend VDNH3_ATTN',
  }),
});

export const PRECISION_MODES = Object.freeze({
  bf16: Object.freeze({
    id: 'bf16',
    name: 'BF16 (Full Precision)',
    bytes_per_param: 2.0,
    sglang_flag: () => '',
    vllm_flag: () => '',
  }),
  fp8: Object.freeze({
    id: 'fp8',
    name: 'FP8 / MXFP8 (Auto-MXFP8 on Blackwell)',
    bytes_per_param: 1.0,
    sglang_flag: (gpu) => (gpu && gpu.is_blackwell ? '--quantization mxfp8' : '--quantization fp8'),
    vllm_flag: () => '--quantization fp8',
  }),
  convrot_int8: Object.freeze({
    id: 'convrot_int8',
    name: 'ConvRot INT8 (Non-B300)',
    bytes_per_param: 1.0,
    sglang_flag: () => '--quantization convrot_int8',
    vllm_flag: () => '--quantization convrot_int8',
  }),
  nvfp4_qad: Object.freeze({
    id: 'nvfp4_qad',
    name: 'NVFP4 QAD (Blackwell SM100/103/120)',
    bytes_per_param: 0.5,
    sglang_flag: () => '',
    vllm_flag: () => '',
  }),
});

export const OFFLOAD_MODES = Object.freeze({
  O0_resident: Object.freeze({
    id: 'O0_resident',
    name: 'O0 Full Resident (Fastest)',
    te_offload: false,
    dit_layerwise: false,
    module_offload: false,
  }),
  O1_te_offload: Object.freeze({
    id: 'O1_te_offload',
    name: 'O1 Text Encoder Layerwise Offload',
    te_offload: true,
    dit_layerwise: false,
    module_offload: false,
  }),
  O2_layerwise_dlo: Object.freeze({
    id: 'O2_layerwise_dlo',
    name: 'O2 DiT Layerwise / DLO Streaming (r=0..50)',
    te_offload: true,
    dit_layerwise: true,
    module_offload: false,
  }),
  O4_module_cpu_offload: Object.freeze({
    id: 'O4_module_cpu_offload',
    name: 'O4 Whole-Module CPU Offload (Min VRAM)',
    te_offload: false,
    dit_layerwise: false,
    module_offload: true,
  }),
});

export const RESOLUTION_PRESETS = Object.freeze([
  { id: '480p', label: '480p (864×480)', width: 864, height: 480 },
  { id: '544p', label: '544p (960×544)', width: 960, height: 544 },
  { id: '768p', label: '768p (1344×768)', width: 1344, height: 768 },
  { id: '1080p', label: '1080p (1920×1088)', width: 1920, height: 1088 },
  { id: '2K', label: '2K (2560×1440)', width: 2560, height: 1440 },
]);

export const DEFAULT_CALIBRATION = Object.freeze({
  model_calibration: {
    vram: {
      sglang: {
        static_weight_overhead_ratio: 1.012,
        dynamic_allocator_ratio: 1.16,
        base_cuda_nccl_single_gpu_gib: 2.4,
        base_cuda_nccl_multi_gpu_gib: 3.0,
        nccl_per_extra_rank_gib: 0.25,
        tp_replicated_dit_bf16_gib: 2.8,
        stage_cache_overlap_ratio: 0.65,
        fsdp_allgather_buffer_bf16_gib: 10.5,
        fsdp_allgather_buffer_quant_gib: 5.5,
        mxfp8_scale_overhead_ratio: 1.03125,
        vdn_state_buffer_at_100k_gib: 5.8,
      },
      vllm_omni: {
        static_weight_overhead_ratio: 1.018,
        dynamic_allocator_ratio: 1.18,
        base_cuda_nccl_single_gpu_gib: 2.6,
        base_cuda_nccl_multi_gpu_gib: 3.4,
        nccl_per_extra_rank_gib: 0.35,
        tp_replicated_dit_bf16_gib: 3.2,
        stage_cache_overlap_ratio: 0.62,
        hsdp_prefetch_buffer_bf16_gib: 5.0,
        hsdp_prefetch_buffer_quant_gib: 2.8,
        mxfp8_scale_overhead_ratio: 1.03125,
        vdn_state_buffer_at_100k_gib: 5.8,
      },
      spark_h3_standalone: {
        static_weight_overhead_ratio: 1.015,
        dynamic_allocator_ratio: 1.18,
        base_cuda_nccl_single_gpu_gib: 2.5,
        base_cuda_nccl_multi_gpu_gib: 3.1,
        nccl_per_extra_rank_gib: 0.25,
        tp_replicated_dit_bf16_gib: 2.8,
        stage_cache_overlap_ratio: 0.65,
        fsdp_allgather_buffer_bf16_gib: 10.5,
        fsdp_allgather_buffer_quant_gib: 5.5,
        mxfp8_scale_overhead_ratio: 1.03125,
        vdn_state_buffer_at_100k_gib: 5.8,
      },
    },
    perf: {
      arch_mfu: {
        sm_90_full: { attn_bf16: 0.67, linear_bf16: 0.61, linear_fp8: 0.45, linear_int8: 0.43, linear_fp4: 0.0 },
        sm_90_h20: { attn_bf16: 0.96, linear_bf16: 0.93, linear_fp8: 0.85, linear_int8: 0.68, linear_fp4: 0.0 },
        sm_120: { attn_bf16: 0.85, linear_bf16: 0.81, linear_fp8: 0.56, linear_int8: 0.50, linear_fp4: 0.42 },
        sm_100: { attn_bf16: 0.60, linear_bf16: 0.58, linear_fp8: 0.44, linear_int8: 0.36, linear_fp4: 0.38 },
        sm_103: { attn_bf16: 0.65, linear_bf16: 0.58, linear_fp8: 0.44, linear_int8: 0.05, linear_fp4: 0.40 },
      },
      engine_efficiency: {
        sglang: 1.00,
        vllm_omni: 0.98,
        spark_h3_standalone: 0.94,
      },
      comm_efficiency: {
        nvlink_gen4_h800: 0.82,
        nvlink_gen4_full: 0.85,
        nvlink_gen5: 0.88,
        pcie_gen5_switch: 0.84,
        pcie_gen5_cross_root: 0.54,
        rdma_400g_8rail: 0.88,
        rdma_400g_shared: 0.88,
      },
      non_dit_base_s_at_b200_768p_5s: {
        encode_s: 1.15,
        vae_decode_s: 2.40,
        mux_overhead_s: 0.45,
      },
      step_sync_overhead_ms_per_step: {
        single_gpu: 8.0,
        multi_gpu_nvlink: 18.0,
        multi_gpu_pcie: 42.0,
        cross_node_rdma: 90.0,
      },
    },
  },
  records: [],
});

/**
 * Exact MiniMax H3 Multimodal Token Computation
 *   n         = ceil(max(round(24 * T_sec) - 5, 0) / 17)
 *   F_aligned = 17 * n + 5
 *   F_lat     = 5 * n + 2
 *   N_vid     = F_lat * floor(H / 32) * floor(W / 32)
 *   N_aud     = 2 * round((F_aligned / 24) * 40)
 *   N_txt     = promptTokens (default 256)
 *   N_ref     = Ref2VA reference frames/audio tokens (0 for T2VA/FL2VA)
 */
export function computeTokens(
  width,
  height,
  durationSec,
  promptTokens = ARCH_CONSTANTS.default_prompt_tokens,
  modality = 'T2VA',
  options = {},
) {
  const W = Math.max(32, Math.round(Number(width) || 1344));
  const H = Math.max(32, Math.round(Number(height) || 768));
  const T = Math.max(0.25, Number(durationSec) || 5.0);
  const N_txt = Math.max(0, Math.round(Number(promptTokens ?? ARCH_CONSTANTS.default_prompt_tokens)));

  const rawFrames = Math.round(ARCH_CONSTANTS.video_fps * T);
  const n = Math.ceil(Math.max(rawFrames - ARCH_CONSTANTS.video_temporal_aligned_offset, 0) / ARCH_CONSTANTS.video_temporal_aligned_stride);
  const F_aligned = ARCH_CONSTANTS.video_temporal_aligned_stride * n + ARCH_CONSTANTS.video_temporal_aligned_offset;
  const F_lat = ARCH_CONSTANTS.video_temporal_latent_stride * n + ARCH_CONSTANTS.video_temporal_latent_offset;

  const hPatches = Math.floor(H / ARCH_CONSTANTS.video_spatial_compression);
  const wPatches = Math.floor(W / ARCH_CONSTANTS.video_spatial_compression);
  const N_vid = F_lat * hPatches * wPatches;
  const N_aud = ARCH_CONSTANTS.audio_channels * Math.round((F_aligned / ARCH_CONSTANTS.video_fps) * ARCH_CONSTANTS.audio_tokens_per_sec_per_channel);

  let N_ref = 0;
  if (modality === 'Ref2VA') {
    const refFrames = Math.max(1, Math.round(Number(options.ref_frames ?? 1)));
    const refAudioSec = Math.max(0, Number(options.ref_audio_sec ?? 0));
    N_ref = refFrames * hPatches * wPatches + ARCH_CONSTANTS.audio_channels * Math.round(refAudioSec * ARCH_CONSTANTS.audio_tokens_per_sec_per_channel);
  }

  const N_total = N_vid + N_aud + N_txt + N_ref;
  const align = ARCH_CONSTANTS.packed_sequence_alignment;
  const N_total_packed_64 = Math.ceil(N_total / align) * align;

  // Exact analytical Attention FLOPs share: 4*N^2*A / (4*N^2*A + 8*N*D*A + 6*N*D*F) = N / (N + 26880)
  const D = ARCH_CONSTANTS.hidden_size;
  const A = ARCH_CONSTANTS.attention_inner_dim;
  const F = ARCH_CONSTANTS.ffn_intermediate_size;
  const attnFlopPerLayer = 4 * N_total * N_total * A;
  const linearFlopPerLayer = (8 * N_total * D * A) + (6 * N_total * D * F);
  const attn_flops_share = attnFlopPerLayer / (attnFlopPerLayer + linearFlopPerLayer);

  return {
    width: W,
    height: H,
    duration_sec: T,
    effective_duration_sec: F_aligned / ARCH_CONSTANTS.video_fps,
    F_aligned,
    F_lat,
    N_vid,
    N_aud,
    N_txt,
    N_ref,
    N_total,
    N_total_packed_64,
    attn_flops_share,
  };
}

/**
 * Normalize user/UI config into a complete canonical object with sensible defaults.
 */
export function normalizeConfig(rawCfg = {}) {
  const gpuId = GPU_ALIASES[rawCfg.gpu_id] || rawCfg.gpu_id || 'b200_180g';
  const gpu = getGpu(gpuId) || GPUS.b200_180g;
  const modelId = MODELS[rawCfg.model_id] ? rawCfg.model_id : 'h3_base';
  const model = MODELS[modelId];
  const engine = rawCfg.engine || (model.engines.includes('sglang') ? 'sglang' : model.engines[0]);
  const precision = PRECISION_MODES[rawCfg.precision] ? rawCfg.precision : 'bf16';
  const attention = ATTENTION_BACKENDS[rawCfg.attention] ? rawCfg.attention : model.default_attention;
  const offload_mode = OFFLOAD_MODES[rawCfg.offload_mode] ? rawCfg.offload_mode : 'O0_resident';

  const total_gpus = Math.max(1, Math.round(Number(rawCfg.total_gpus ?? 4)));
  const dp = Math.max(1, Math.round(Number(rawCfg.dp ?? 1)));
  const tp = Math.max(1, Math.round(Number(rawCfg.tp ?? 1)));
  const ring = Math.max(1, Math.round(Number(rawCfg.ring ?? 1)));
  const allgather_kv = Math.max(1, Math.round(Number(rawCfg.allgather_kv ?? 1)));
  const ulysses = rawCfg.ulysses != null
    ? Math.max(1, Math.round(Number(rawCfg.ulysses)))
    : Math.max(1, Math.round(total_gpus / (dp * tp * ring * allgather_kv)));
  const cfg_parallel = Math.max(1, Math.round(Number(rawCfg.cfg_parallel ?? 1)));

  const nnodes = Math.max(1, Math.ceil(total_gpus / 8));
  const defaultEncoderFold = nnodes === 1;
  const encoder_fold = rawCfg.encoder_fold !== undefined ? Boolean(rawCfg.encoder_fold) : defaultEncoderFold;

  // Default Online AdaLN ON for resident unquantized BF16 where supported unless explicitly specified
  const defaultAdalnOnline = precision === 'bf16' && offload_mode !== 'O4_module_cpu_offload';
  const adaln_online = rawCfg.adaln_online !== undefined ? Boolean(rawCfg.adaln_online) : defaultAdalnOnline;

  const fsdp_hsdp = Boolean(rawCfg.fsdp_hsdp ?? false);
  const hsdp_shard_layers = Math.max(0, Math.min(ARCH_CONSTANTS.num_layers, Math.round(Number(rawCfg.hsdp_shard_layers ?? 50))));
  const resident_layers = Math.max(0, Math.min(ARCH_CONSTANTS.num_layers, Math.round(Number(rawCfg.resident_layers ?? (offload_mode === 'O2_layerwise_dlo' ? 20 : 50)))));
  const vae_tiling = rawCfg.vae_tiling !== undefined ? Boolean(rawCfg.vae_tiling) : true;
  const cache_dit = Boolean(rawCfg.cache_dit ?? false);
  const dual_partition = Boolean(rawCfg.dual_partition ?? false);
  const quantize_text_encoder = Boolean(rawCfg.quantize_text_encoder ?? false);

  const interconnect = INTERCONNECTS[rawCfg.interconnect]
    ? rawCfg.interconnect
    : (nnodes > 1 ? 'rdma_400g_8rail' : 'intra_nvlink');
  const pcie_topology = rawCfg.pcie_topology === 'switch' ? 'switch' : (total_gpus <= 2 ? 'switch' : 'cross_root');

  const width = Math.max(32, Math.round(Number(rawCfg.width ?? 1344)));
  const height = Math.max(32, Math.round(Number(rawCfg.height ?? 768)));
  const duration_sec = Math.max(0.5, Number(rawCfg.duration_sec ?? 5.0));
  const prompt_tokens = Math.max(0, Math.round(Number(rawCfg.prompt_tokens ?? ARCH_CONSTANTS.default_prompt_tokens)));
  const modality = rawCfg.modality || (model.modalities.includes('T2VA') ? 'T2VA' : model.modalities[0]);
  const ref_frames = Math.max(1, Math.round(Number(rawCfg.ref_frames ?? 1)));
  const ref_audio_sec = Math.max(0, Number(rawCfg.ref_audio_sec ?? 0));

  const concurrency = Math.max(1, Math.round(Number(rawCfg.concurrency ?? 1)));
  const concurrency_mode = rawCfg.concurrency_mode || 'fifo_queue';
  const vae_patch_parallel = rawCfg.vae_patch_parallel != null
    ? Math.max(1, Math.round(Number(rawCfg.vae_patch_parallel)))
    : 1;

  return {
    gpu_id: gpu.id,
    engine,
    model_id: modelId,
    precision,
    attention,
    offload_mode,
    resident_layers,
    adaln_online,
    encoder_fold,
    fsdp_hsdp,
    hsdp_shard_layers,
    vae_tiling,
    cache_dit,
    dual_partition,
    quantize_text_encoder,
    interconnect,
    pcie_topology,
    total_gpus,
    nnodes,
    dp,
    tp,
    ulysses,
    ring,
    allgather_kv,
    cfg_parallel,
    vae_patch_parallel,
    width,
    height,
    duration_sec,
    prompt_tokens,
    modality,
    ref_frames,
    ref_audio_sec,
    concurrency,
    concurrency_mode,
  };
}

/**
 * Validate configuration against all hardware, engine, parallelism, attention,
 * offload, and cache hard exclusions.
 * Returns { valid, errors, warnings, autofix }.
 */
export function validateConfig(rawCfg) {
  const cfg = normalizeConfig(rawCfg);
  const gpu = getGpu(cfg.gpu_id);
  const model = MODELS[cfg.model_id];
  const attn = ATTENTION_BACKENDS[cfg.attention];

  const errors = [];
  const warnings = [];
  const autofix = {};

  if (!gpu) {
    errors.push({ code: 'UNKNOWN_GPU', message: `Unknown GPU profile: ${rawCfg.gpu_id}` });
    return { valid: false, errors, warnings, autofix };
  }

  // 1. CFG Parallel exclusion (H3 is CFG-distilled, guidance_scale = 1.0)
  if (cfg.cfg_parallel > 1) {
    errors.push({
      code: 'CFG_PARALLEL_UNSUPPORTED',
      message: 'MiniMax H3 is CFG-distilled (guidance_scale=1.0, 1 branch). CFG Parallel is invalid (vLLM raises an error; SGLang wastes GPUs).',
    });
    autofix.cfg_parallel = 1;
  }

  // 2. Engine vs Model compatibility
  if (!model.engines.includes(cfg.engine)) {
    errors.push({
      code: 'MODEL_ENGINE_UNSUPPORTED',
      message: `${model.name} is not supported on ${cfg.engine}. Supported engines: ${model.engines.join(', ')}.`,
    });
    autofix.engine = model.engines[0];
  }

  // 3. Hardware vs Precision exclusions
  if (cfg.precision === 'convrot_int8' && !gpu.supports_int8_tc) {
    errors.push({
      code: 'B300_CONVROT_INT8_UNSUPPORTED',
      message: `${gpu.short_name} (${gpu.sm_cc}) has minimal INT8 Tensor Core throughput (0.15 POPS) and SGLang explicitly rejects convrot_int8 on sm_103.`,
    });
    autofix.precision = 'fp8';
  }
  if (cfg.precision === 'nvfp4_qad' && !gpu.supports_nvfp4) {
    errors.push({
      code: 'HOPPER_NVFP4_UNSUPPORTED',
      message: `${gpu.short_name} (${gpu.sm_cc}) lacks native FP4 Tensor Cores; NVFP4 QAD requires Blackwell (sm_100/sm_103/sm_120).`,
    });
    autofix.precision = 'fp8';
  }

  // 4. Hardware vs Attention exclusions
  if (gpu.sm_cc === 'sm_103' && (cfg.attention === 'subblock_75' || cfg.attention === 'subblock_80')) {
    errors.push({
      code: 'B300_SUBBLOCK_UNSUPPORTED',
      message: 'B300 (sm_103) rejects subblock_sparse_attn in SGLang Diffusion; use trtllm_skip_softmax or sol_attn instead.',
    });
    autofix.attention = 'trtllm_skip_softmax';
  }
  if (attn.is_trtllm && !gpu.supports_trtllm_attn) {
    errors.push({
      code: 'TRTLLM_ATTN_UNSUPPORTED',
      message: `${attn.name} requires Blackwell datacenter SM100/SM103 (B200/B300). Not supported on ${gpu.short_name} (${gpu.sm_cc}).`,
    });
    autofix.attention = gpu.sm_cc === 'sm_120' ? 'sol_attn' : 'subblock_75';
  }
  if (gpu.sm_cc === 'sm_120' && cfg.engine === 'sglang' && cfg.attention === 'vsa_h3') {
    errors.push({
      code: 'PRO6000_SGLANG_VSA_UNSUPPORTED',
      message: 'RTX PRO 6000 (sm_120) does not support SGLang video_sparse_attn_h3; switch engine to vLLM-Omni (FASTVIDEO_VSA).',
    });
    autofix.engine = 'vllm_omni';
  }
  if (gpu.sm_cc === 'sm_120' && cfg.engine === 'vllm_omni' && (cfg.attention === 'subblock_75' || cfg.attention === 'subblock_80')) {
    errors.push({
      code: 'PRO6000_FA4_SUBBLOCK_UNSUPPORTED',
      message: 'RTX PRO 6000 (sm_120) does not support vLLM FA4 SubBlock; use SGLang subblock_sparse_attn/sol_attn or Dense CUDNN_ATTN.',
    });
    autofix.engine = 'sglang';
  }
  if (attn.is_spark_h3 && !gpu.supports_spark_h3) {
    errors.push({
      code: 'SPARK_H3_SM100_UNSUPPORTED',
      message: `Spark-H3 SM100/SM103 kernel is WIP; supported on SM90 (H800/H20) and SM120 (RTX PRO 6000) only.`,
    });
    autofix.attention = 'sol_attn';
  }
  if (cfg.engine === 'vllm_omni' && (cfg.attention === 'sol_attn' || cfg.attention === 'sage_sol' || cfg.attention === 'cube_sparse')) {
    errors.push({
      code: 'VLLM_ATTN_BACKEND_UNSUPPORTED',
      message: `${attn.name} is an SGLang Diffusion backend and is not available in vLLM-Omni.`,
    });
    autofix.engine = 'sglang';
  }
  if (attn.is_spark_h3 && cfg.engine !== 'spark_h3_standalone') {
    warnings.push({
      code: 'SPARK_H3_STANDALONE_NOTE',
      message: 'Spark-H3 is not yet merged into SGLang/vLLM-Omni; runs via standalone third_party/Spark-H3 runtime.',
    });
  }

  // 5. Model vs Attention semantic pairing
  if (model.required_attention && cfg.attention !== model.required_attention) {
    errors.push({
      code: 'MODEL_ATTENTION_MISMATCH',
      message: `${model.name} requires attention backend '${model.required_attention}', got '${cfg.attention}'.`,
    });
    autofix.attention = model.required_attention;
  }
  if (attn.sparse_family === 'vdn' && model.family !== 'vdn') {
    errors.push({
      code: 'VDN_ATTN_REQUIRES_VDN_MODEL',
      message: 'VDN Hybrid attention requires a VDN-H3 checkpoint (vdn_50s or vdn_8s).',
    });
    autofix.model_id = 'vdn_8s';
  }
  if (attn.sparse_family === 'fasth3' && model.sparse_family !== 'fasth3') {
    errors.push({
      code: 'VSA_REQUIRES_FASTH3_VSA_MODEL',
      message: 'VSA-H3 attention requires a VSA-trained FastH3 checkpoint (fasth3_v1_4s_vsa, fasth3_v2_8s_vsa, or fasth3_omni_8s_vsa).',
    });
    autofix.model_id = 'fasth3_v2_8s_vsa';
  }

  // 6. Interconnect & NVLink warnings/exclusions
  if (!gpu.has_nvlink && cfg.total_gpus > 1 && cfg.interconnect === 'intra_nvlink') {
    warnings.push({
      code: 'PRO6000_NO_NVLINK_PCIE_FALLBACK',
      message: `${gpu.short_name} has NO NVLink; automatically modeling PCIe Gen5 x16 (${cfg.pcie_topology === 'switch' ? '52 GB/s switch' : '30 GB/s cross-root'}).`,
    });
  }
  if (cfg.nnodes > 1 && cfg.interconnect === 'intra_nvlink') {
    warnings.push({
      code: 'MULTI_NODE_NEEDS_RDMA',
      message: `${cfg.total_gpus} GPUs span ${cfg.nnodes} nodes; cross-node communication automatically falls back to 400Gbps RDMA.`,
    });
  }
  if (cfg.nnodes > 1 && cfg.engine === 'vllm_omni') {
    warnings.push({
      code: 'VLLM_MULTINODE_UNVERIFIED',
      message: 'vLLM-Omni cross-node MiniMax H3 is marked experimental/unverified in official docs.',
    });
  }

  // 7. Ring SP / AllGather-KV vs Sparse Attention exclusion
  if ((cfg.ring > 1 || cfg.allgather_kv > 1) && attn.is_sparse) {
    errors.push({
      code: 'RING_OR_AGKV_SPARSE_UNSUPPORTED',
      message: 'Ring SP > 1 and AllGather-KV > 1 only support Dense attention; all sparse attention backends reject Ring/AllGather-KV SP.',
    });
    autofix.attention = 'dense';
  }
  if (cfg.allgather_kv > 1 && cfg.engine === 'sglang') {
    errors.push({
      code: 'SGLANG_AGKV_UNSUPPORTED',
      message: 'SGLang Diffusion does not support AllGather-KV SP; use Ring SP (--ring-degree) instead.',
    });
    autofix.ring = cfg.allgather_kv;
    autofix.allgather_kv = 1;
  }

  // 8. vLLM-Omni + VDN-H3 rejects Ulysses/Ring SP (TP only)
  if (cfg.engine === 'vllm_omni' && (model.family === 'vdn' || cfg.attention === 'vdn_hybrid') && (cfg.ulysses > 1 || cfg.ring > 1 || cfg.allgather_kv > 1)) {
    errors.push({
      code: 'VLLM_VDN_TP_ONLY',
      message: 'vLLM-Omni VDNH3_ATTN supports Tensor Parallelism (TP) only and rejects Ulysses/Ring SP.',
    });
    autofix.tp = Math.min(8, Math.max(1, Math.floor(cfg.total_gpus / cfg.dp)));
    autofix.ulysses = 1;
    autofix.ring = 1;
    autofix.allgather_kv = 1;
  }

  // 9. Parallelism divisibility & world-size constraints
  const validTps = [1, 2, 4, 8];
  if (!validTps.includes(cfg.tp)) {
    errors.push({
      code: 'INVALID_TP_SIZE',
      message: `TP size (${cfg.tp}) must be a power of two in {1, 2, 4, 8} (H3 has 56 heads and audio output dim 32).`,
    });
    autofix.tp = validTps.reduce((prev, curr) => (Math.abs(curr - cfg.tp) < Math.abs(prev - cfg.tp) ? curr : prev), 1);
  }
  if (cfg.engine === 'sglang') {
    if ((cfg.tp * cfg.ulysses) > 8 || (8 % (cfg.tp * cfg.ulysses) !== 0)) {
      errors.push({
        code: 'SGLANG_TP_ULYSSES_DIVISIBILITY',
        message: `SGLang Diffusion requires (tp_size × ulysses_degree) to divide 8; got tp=${cfg.tp} × ulysses=${cfg.ulysses} = ${cfg.tp * cfg.ulysses}.`,
      });
      const targetPerNode = Math.min(8, Math.max(1, Math.floor(cfg.total_gpus / cfg.dp)));
      const fixedTp = validTps.includes(cfg.tp) && targetPerNode % cfg.tp === 0 ? cfg.tp : 1;
      autofix.tp = fixedTp;
      autofix.ulysses = Math.max(1, Math.min(8 / fixedTp, Math.floor(targetPerNode / fixedTp)));
    }
  } else if (cfg.engine === 'vllm_omni') {
    const headsPerTp = ARCH_CONSTANTS.num_attention_heads / cfg.tp;
    if (!Number.isInteger(headsPerTp) || (headsPerTp % cfg.ulysses !== 0)) {
      errors.push({
        code: 'VLLM_HEAD_DIVISIBILITY',
        message: `vLLM-Omni requires (56 / TP) % USP == 0; got TP=${cfg.tp}, USP=${cfg.ulysses}.`,
      });
      autofix.ulysses = 1;
    }
    if (cfg.fsdp_hsdp && (cfg.tp > 1 || cfg.dp > 1)) {
      errors.push({
        code: 'VLLM_HSDP_MUTEX_TP_DP',
        message: 'vLLM-Omni HSDP (--use-hsdp) is mutually exclusive with TP > 1 and DP > 1.',
      });
      autofix.tp = 1;
      autofix.dp = 1;
    }
  }

  const product = cfg.dp * cfg.tp * cfg.ulysses * cfg.ring * cfg.allgather_kv;
  if (product !== cfg.total_gpus) {
    errors.push({
      code: 'PARALLEL_WORLD_SIZE_MISMATCH',
      message: `Parallel product DP(${cfg.dp})×TP(${cfg.tp})×U(${cfg.ulysses})×Ring(${cfg.ring})×AG(${cfg.allgather_kv}) = ${product} != total_gpus (${cfg.total_gpus}).`,
    });
    const perReplica = Math.max(1, Math.floor(cfg.total_gpus / cfg.dp));
    if (perReplica <= 8 && (8 % perReplica === 0)) {
      autofix.tp = 1;
      autofix.ulysses = perReplica;
      autofix.ring = 1;
      autofix.allgather_kv = 1;
    } else if (perReplica === 16) {
      autofix.tp = 1;
      autofix.ulysses = 8;
      autofix.ring = 2;
      autofix.allgather_kv = 1;
    }
  }

  // 10. Cache-DiT exclusions
  if (cfg.cache_dit) {
    if (model.family === 'fasth3') {
      errors.push({
        code: 'CACHE_DIT_FASTH3_UNSUPPORTED',
        message: 'Cache-DiT is incompatible with FastH3 checkpoints.',
      });
      autofix.cache_dit = false;
    }
    if (model.family === 'vdn') {
      errors.push({
        code: 'CACHE_DIT_VDN_UNSUPPORTED',
        message: 'Cache-DiT is incompatible with VDN-H3 hybrid attention.',
      });
      autofix.cache_dit = false;
    }
    if (cfg.engine === 'sglang' && cfg.fsdp_hsdp) {
      errors.push({
        code: 'CACHE_DIT_FSDP_UNSUPPORTED',
        message: 'SGLang --enable-cache-dit is incompatible with --use-fsdp-inference.',
      });
      autofix.cache_dit = false;
    }
    if (cfg.concurrency_mode === 'vllm_step_cobatch') {
      errors.push({
        code: 'CACHE_DIT_STEP_EXEC_UNSUPPORTED',
        message: 'vLLM --step-execution is mutually exclusive with Cache-DiT.',
      });
      autofix.cache_dit = false;
    }
    if (model.nfe <= 8 && model.family !== 'fasth3' && model.family !== 'vdn') {
      warnings.push({
        code: 'CACHE_DIT_LOW_NFE_WARNING',
        message: `Cache-DiT provides minimal benefit on ${model.nfe}-step distilled models and may degrade quality.`,
      });
    }
  }

  // 11. Concurrency mode exclusions
  if (cfg.concurrency_mode === 'vllm_step_cobatch') {
    if (cfg.engine !== 'vllm_omni') {
      errors.push({
        code: 'STEP_COBATCH_VLLM_ONLY',
        message: 'Step-level co-batching (--step-execution) is supported only in vLLM-Omni (SGLang DiT is always batch=1 FIFO/DP).',
      });
      autofix.engine = 'vllm_omni';
    }
    if (cfg.attention !== 'dense') {
      errors.push({
        code: 'STEP_COBATCH_DENSE_ONLY',
        message: 'vLLM --step-execution requires Dense FLASH_ATTN.',
      });
      autofix.attention = 'dense';
    }
    if (cfg.offload_mode === 'O2_layerwise_dlo') {
      errors.push({
        code: 'STEP_COBATCH_DLO_UNSUPPORTED',
        message: 'vLLM --step-execution is mutually exclusive with Distributed Layerwise Offload (DLO).',
      });
      autofix.offload_mode = 'O0_resident';
    }
  }

  // 12. Single-GPU 80G BF16 resident hard OOM warning/exclusion
  if (cfg.gpu_id === 'h800_80g' && cfg.total_gpus === 1 && cfg.precision === 'bf16' && cfg.offload_mode === 'O0_resident') {
    errors.push({
      code: 'H800_1GPU_BF16_RESIDENT_OOM',
      message: 'Single H800 80G cannot fit BF16 full resident (weights alone exceed 79.65 GiB). Use TP>=2, FSDP, FP8+Online AdaLN, or Offload (O1/O2/O4).',
    });
    autofix.offload_mode = 'O2_layerwise_dlo';
    autofix.resident_layers = 20;
  }

  // 13. Modality check
  if (!model.modalities.includes(cfg.modality)) {
    warnings.push({
      code: 'MODALITY_NOT_LISTED',
      message: `${model.name} officially supports [${model.modalities.join(', ')}]; '${cfg.modality}' may not be supported.`,
    });
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    autofix,
  };
}

/**
 * Continuous tiled VAE working memory model (GiB) calibrated to baselines.yaml:
 *   480p 5s -> 1.8, 768p 5s -> 4.2, 768p 10s -> 4.8, 768p 15s -> 5.4, 1080p 5s -> 6.5, 2K 5s -> 9.5
 */
function estimateVaeDecodeMemGib(tokens, vaeTiling, vaePatchParallel, skipsVideoVae) {
  if (skipsVideoVae) {
    // pi-H3 DWD pixel head skips 36-layer Video VAE; only Audio VAE + pixel buffer remain
    return 0.65;
  }
  const mpix = (tokens.width * tokens.height) / (1344 * 768);
  const durFactor = 1.0 + 0.143 * Math.max(0, (tokens.duration_sec - 5.0) / 5.0);
  // Tiled working memory scales sublinearly in spatial MPix (due to tiling) + slight temporal overhead
  const tiledWorkingBase = (4.2 * Math.pow(mpix, 0.72) * durFactor) / Math.pow(Math.max(1, vaePatchParallel), 0.35);
  const workingGib = vaeTiling ? tiledWorkingBase : tiledWorkingBase * 4.2 * Math.pow(tokens.duration_sec / 5.0, 0.65);

  // FP32 RGB assembly buffer: 1.7 * 3 * F_aligned * H * W * 4 B / 1024^3
  // Note: when tiling + chunked CPU/NVENC streaming is active at multi-GPU, peak device RGB slice is bounded
  const fullRgbBytes = 1.7 * 3 * tokens.F_aligned * tokens.height * tokens.width * 4;
  const rgbGib = fullRgbBytes / (1024 ** 3);

  return workingGib + rgbGib;
}

/**
 * Compute analytical VRAM breakdown and peak per-GPU memory (GiB).
 */
function computeVram(cfg, gpu, model, tokens, vramCal) {
  const W = ARCH_CONSTANTS.weights_gib;
  const B = ARCH_CONSTANTS.buffers_kib_per_tok;
  const perReplicaGpus = Math.max(1, Math.floor(cfg.total_gpus / cfg.dp));
  const sp = Math.max(1, cfg.ulysses * cfg.ring * cfg.allgather_kv);
  const localGpusPerNode = Math.min(perReplicaGpus, 8);
  const isMxfp8 = cfg.precision === 'fp8' && gpu.is_blackwell;
  const scaleMult = isMxfp8 ? (vramCal.mxfp8_scale_overhead_ratio ?? 1.03125) : 1.0;

  // 1. Unsharded DiT core & AdaLN & extra branch weights by precision
  let ditCoreFull = W.dit_core_bf16;
  let adalnFull = W.adaln_bf16;
  let extraFull = model.extra_vram_bf16_gib;
  let prefetchSlot = W.layerwise_prefetch_slot_bf16;

  if (cfg.precision === 'fp8') {
    ditCoreFull = W.dit_core_fp8 * scaleMult + W.dit_core_fp8_fp32_islands;
    adalnFull = W.adaln_fp8 * scaleMult;
    extraFull = model.extra_vram_fp8_gib * scaleMult;
    prefetchSlot = W.layerwise_prefetch_slot_fp8;
  } else if (cfg.precision === 'convrot_int8') {
    ditCoreFull = W.dit_core_int8 + W.dit_core_int8_scales_fp32;
    adalnFull = W.adaln_int8;
    extraFull = model.extra_vram_int8_gib;
    prefetchSlot = W.layerwise_prefetch_slot_int8;
  } else if (cfg.precision === 'nvfp4_qad') {
    ditCoreFull = W.dit_core_nvfp4 + W.dit_core_nvfp4_fp32_islands;
    adalnFull = W.adaln_nvfp4;
    extraFull = model.extra_vram_nvfp4_gib;
    prefetchSlot = W.layerwise_prefetch_slot_nvfp4;
  }

  // Dual-partition (fl2va + ref2va) keeps two DiT sets resident
  const dualMult = cfg.dual_partition ? 2.0 : 1.0;

  // Sharding across TP and FSDP/HSDP
  let ditShardFactor = cfg.tp;
  let fsdpBufferGib = 0.0;
  if (cfg.fsdp_hsdp && perReplicaGpus > 1) {
    if (cfg.engine === 'sglang') {
      ditShardFactor = perReplicaGpus;
      fsdpBufferGib = cfg.precision === 'bf16'
        ? (vramCal.fsdp_allgather_buffer_bf16_gib ?? 10.5)
        : (vramCal.fsdp_allgather_buffer_quant_gib ?? 5.5);
    } else {
      // vLLM-Omni Partial / Full HSDP shards hsdp_shard_layers / 50 across perReplicaGpus
      const shardedFrac = cfg.hsdp_shard_layers / ARCH_CONSTANTS.num_layers;
      const effectiveFrac = (1 - shardedFrac) + (shardedFrac / perReplicaGpus);
      ditShardFactor = cfg.tp / effectiveFrac;
      fsdpBufferGib = cfg.precision === 'bf16'
        ? (vramCal.hsdp_prefetch_buffer_bf16_gib ?? 5.0)
        : (vramCal.hsdp_prefetch_buffer_quant_gib ?? 2.8);
    }
  }

  // Non-sharded DiT modules (patch embeddings, RMSNorms, time/audio heads) remain replicated under TP > 1
  const tpReplicatedFull = cfg.tp > 1
    ? (vramCal.tp_replicated_dit_bf16_gib ?? 2.8) * (cfg.precision === 'bf16' ? 1.0 : 0.7)
    : 0.0;
  const ditCoreShardable = Math.max(0, ditCoreFull - tpReplicatedFull);
  let dit_core = ((ditCoreShardable / ditShardFactor) + tpReplicatedFull) * dualMult;
  let adaln = cfg.adaln_online
    ? W.adaln_online_cache * dualMult
    : (adalnFull * dualMult) / ditShardFactor;
  let extra_branch = extraFull / ditShardFactor;

  // Layerwise / DLO DiT streaming: blocks.r..49 stream both core linears AND in-block adaln_proj
  if (cfg.offload_mode === 'O2_layerwise_dlo') {
    const resFrac = cfg.resident_layers / ARCH_CONSTANTS.num_layers;
    dit_core = dit_core * resFrac + (prefetchSlot / cfg.tp);
    if (!cfg.adaln_online) {
      adaln = adaln * resFrac + (0.95 / cfg.tp);
    }
    extra_branch = extra_branch * resFrac + (extraFull > 0 ? 0.35 / cfg.tp : 0);
  }

  // 2. Text Encoder (Qwen3-VL-32B pruned 50L; T2VA omits ViT = 46.40 GiB, FL2VA/Ref2VA = 47.97 GiB)
  // Empirical Step 2 calibration: vLLM-Omni `--quantization fp8` quantizes BOTH DiT and Qwen3-VL by default
  // (confirmed on GB200-E 1x/2x/4x FP8: 75.2/61.7/52.9 GiB & H20 4x FP8: 36.2 GiB).
  const teIsQuantized = (cfg.quantize_text_encoder && cfg.precision !== 'bf16')
    || (cfg.engine === 'vllm_omni' && cfg.precision === 'fp8');
  const teBaseFull = teIsQuantized
    ? W.text_encoder_fp8
    : (cfg.modality === 'T2VA' ? W.text_encoder_t2va_bf16 : W.text_encoder_vit_bf16);

  let text_encoder = teBaseFull;
  if (cfg.offload_mode === 'O1_te_offload' || cfg.offload_mode === 'O2_layerwise_dlo') {
    text_encoder = W.text_encoder_layerwise_buf;
  } else if (cfg.encoder_fold && localGpusPerNode > 1) {
    text_encoder = teBaseFull / localGpusPerNode;
  }

  // 3. Video + Audio VAE Weights
  let videoVaeWeight = W.video_vae_total_bf16;
  if (model.skips_video_vae) {
    videoVaeWeight = 0.0;
  } else if (cfg.precision === 'nvfp4_qad' && model.supports_nvfp4_vae) {
    videoVaeWeight = W.video_vae_decoder_nvfp4 + W.video_vae_encoder_fp32;
  }
  const vae_weights = videoVaeWeight + W.audio_vae_fp32;

  // 4. Dynamic Activations & Communication Buffers
  const bActive = cfg.concurrency_mode === 'vllm_step_cobatch' ? cfg.concurrency : 1;
  const nLocal = tokens.N_total / sp;
  const kibToGib = 1 / 1048576;

  // TP shards FFN intermediate & QKV projections while residual stream stays replicated
  const tpActFactor = 0.25 + 0.75 / cfg.tp;
  let dit_activations = B.dit_activation * kibToGib * bActive * nLocal * tpActFactor;

  // VDN hybrid adds chunkwise Gated DeltaNet recurrent state + sliding-window workspace
  if (model.family === 'vdn' || cfg.attention === 'vdn_hybrid') {
    const vdnStateBase = vramCal.vdn_state_buffer_at_100k_gib ?? 5.8;
    const seqScale = Math.max(0.35, tokens.N_total / 104222);
    dit_activations += vdnStateBase * seqScale * bActive * (0.60 + 0.40 / Math.sqrt(sp));
  }

  let comm_buffers = 0.0;
  if (cfg.ulysses > 1) {
    comm_buffers += B.ulysses_comm * kibToGib * bActive * (nLocal / (0.5 + 0.5 * cfg.tp));
  }
  if (cfg.ring > 1) {
    comm_buffers += B.ring_comm * kibToGib * bActive * nLocal;
  }
  if (cfg.allgather_kv > 1) {
    comm_buffers += B.allgather_kv_comm * kibToGib * bActive * nLocal;
  }
  if (cfg.tp > 1) {
    comm_buffers += B.tp_allreduce_workspace * kibToGib * bActive * nLocal;
  }
  comm_buffers += fsdpBufferGib;

  // Encode stage transient activation (prompt/image encoding in Qwen3-VL)
  const encode_activations = 1.2 + (cfg.modality === 'Ref2VA' ? 0.9 : 0.0);

  // VAE Decode working memory + FP32 RGB assembly buffer
  const vae_decode = estimateVaeDecodeMemGib(tokens, cfg.vae_tiling, cfg.vae_patch_parallel, model.skips_video_vae);

  // Runtime base (CUDA context + cuDNN + NCCL communicators scaling with rank count & process groups)
  const extraRanks = Math.max(0, perReplicaGpus - 1);
  const dualGroupOverhead = (cfg.tp > 1 && cfg.ulysses > 1) ? 0.85 : 0.0;
  const runtime_overhead = perReplicaGpus === 1
    ? (vramCal.base_cuda_nccl_single_gpu_gib ?? 2.4)
    : (vramCal.base_cuda_nccl_multi_gpu_gib ?? 3.0)
      + extraRanks * (vramCal.nccl_per_extra_rank_gib ?? 0.25)
      + dualGroupOverhead
      + (cfg.nnodes > 1 ? 0.6 : 0.0);

  const staticOverhead = vramCal.static_weight_overhead_ratio ?? 1.012;
  const dynAllocRatio = vramCal.dynamic_allocator_ratio ?? 1.16;
  const stageOverlap = vramCal.stage_cache_overlap_ratio ?? 0.65;

  let peakBeforeAlloc = 0;
  let dominant_stage = 'denoise';
  let breakdown;

  if (cfg.offload_mode === 'O4_module_cpu_offload') {
    // Whole-module swap: only active stage's module resides on GPU
    const stageEncodeW = text_encoder;
    const stageEncodeD = encode_activations;
    const stageDenoiseW = dit_core + adaln + extra_branch;
    const stageDenoiseD = dit_activations + comm_buffers;
    const stageVaeW = vae_weights;
    const stageVaeD = vae_decode;

    const totalEncode = stageEncodeW * staticOverhead + stageEncodeD * dynAllocRatio;
    const totalDenoise = stageDenoiseW * staticOverhead + stageDenoiseD * dynAllocRatio;
    const totalVae = stageVaeW * staticOverhead + stageVaeD * dynAllocRatio;

    let activeW = stageDenoiseW;
    let activeD = stageDenoiseD;
    if (totalDenoise >= totalEncode && totalDenoise >= totalVae) {
      dominant_stage = 'denoise';
      activeW = stageDenoiseW;
      activeD = stageDenoiseD;
    } else if (totalEncode >= totalVae) {
      dominant_stage = 'encode';
      activeW = stageEncodeW;
      activeD = stageEncodeD;
    } else {
      dominant_stage = 'vae_decode';
      activeW = stageVaeW;
      activeD = stageVaeD;
    }
    const allocator_headroom = activeW * (staticOverhead - 1.0) + activeD * (dynAllocRatio - 1.0);
    const peak_gib = activeW + activeD + runtime_overhead + allocator_headroom;
    breakdown = {
      dit_core: dominant_stage === 'denoise' ? dit_core : 0,
      adaln: dominant_stage === 'denoise' ? adaln : 0,
      text_encoder: dominant_stage === 'encode' ? text_encoder : 0,
      vae_weights: dominant_stage === 'vae_decode' ? vae_weights : 0,
      extra_branch: dominant_stage === 'denoise' ? extra_branch : 0,
      dit_activations: dominant_stage === 'denoise' ? dit_activations : (dominant_stage === 'encode' ? encode_activations : 0),
      comm_buffers: dominant_stage === 'denoise' ? comm_buffers : 0,
      vae_decode: dominant_stage === 'vae_decode' ? vae_decode : 0,
      runtime_overhead,
      allocator_headroom,
    };

    const usable_gib = gpu.usable_gib;
    const headroom_gib = usable_gib - peak_gib;
    const host_ram_gib = computeHostRamGib(cfg, ditCoreFull, adalnFull, extraFull, teBaseFull, vae_weights, perReplicaGpus);
    return {
      peak_gib,
      usable_gib,
      headroom_gib,
      oom: peak_gib > usable_gib,
      oom_margin_pct: (headroom_gib / usable_gib) * 100,
      dominant_stage,
      host_ram_gib,
      breakdown,
    };
  }

  // Resident / O1 / O2 modes: all resident weights stay allocated across stages.
  const residentWeights = dit_core + adaln + text_encoder + vae_weights + extra_branch;
  const denoiseDynamic = dit_activations + comm_buffers;
  const stageEncodeTotal = residentWeights + encode_activations;
  const stageDenoiseTotal = residentWeights + denoiseDynamic;
  const stageVaeTotal = residentWeights + vae_decode;

  if (stageDenoiseTotal >= stageVaeTotal && stageDenoiseTotal >= stageEncodeTotal) {
    dominant_stage = 'denoise';
  } else if (stageVaeTotal >= stageEncodeTotal) {
    dominant_stage = 'vae_decode';
  } else {
    dominant_stage = 'encode';
  }

  // PyTorch caching allocator keeps partially overlapping high-water segments between denoise & VAE decode.
  // Under high VRAM pressure (>92% of usable_gib), CUDACachingAllocator::release_cached_blocks() flushes
  // inter-stage free blocks (reducing cross-stage overlap toward 0.12) without altering live allocations.
  const baseDynamic = Math.max(encode_activations, denoiseDynamic, vae_decode);
  const overlapPool = Math.min(denoiseDynamic, vae_decode);
  const lazyCombinedDynamic = baseDynamic + stageOverlap * overlapPool;
  const lazyAlloc = residentWeights * (staticOverhead - 1.0) + lazyCombinedDynamic * (dynAllocRatio - 1.0);
  const lazyPeak = residentWeights + lazyCombinedDynamic + runtime_overhead + lazyAlloc;

  let effectiveStageOverlap = stageOverlap;
  let effectiveDynAllocRatio = dynAllocRatio;
  if (lazyPeak > gpu.usable_gib * 0.92) {
    // Reclaim cached cross-stage blocks under memory pressure (never masks true live OOM)
    effectiveStageOverlap = 0.12;
    effectiveDynAllocRatio = 1.06;
  }

  const combinedDynamic = baseDynamic + effectiveStageOverlap * overlapPool;
  const allocator_headroom = residentWeights * (staticOverhead - 1.0) + combinedDynamic * (effectiveDynAllocRatio - 1.0);
  peakBeforeAlloc = residentWeights + combinedDynamic + runtime_overhead;
  const peak_gib = peakBeforeAlloc + allocator_headroom;

  // Attribute dynamic memory cleanly so breakdown sums to peak_gib
  const sumStaticAndDyn = residentWeights + dit_activations + comm_buffers + vae_decode + runtime_overhead;
  const allocExact = Math.max(0, peak_gib - sumStaticAndDyn);
  // If combinedDynamic < (dit_activations + comm_buffers + vae_decode), scale the non-dominant dynamic portion proportionally in display
  let dispDitAct = dit_activations;
  let dispComm = comm_buffers;
  let dispVaeDec = vae_decode;
  let dispAlloc = allocator_headroom;
  if (denoiseDynamic + vae_decode > combinedDynamic && (denoiseDynamic + vae_decode) > 0) {
    const dynScale = combinedDynamic / (denoiseDynamic + vae_decode);
    dispDitAct = dit_activations * dynScale;
    dispComm = comm_buffers * dynScale;
    dispVaeDec = vae_decode * dynScale;
    dispAlloc = peak_gib - (residentWeights + dispDitAct + dispComm + dispVaeDec + runtime_overhead);
  } else {
    dispAlloc = allocExact;
  }

  breakdown = {
    dit_core,
    adaln,
    text_encoder,
    vae_weights,
    extra_branch,
    dit_activations: dispDitAct,
    comm_buffers: dispComm,
    vae_decode: dispVaeDec,
    runtime_overhead,
    allocator_headroom: dispAlloc,
  };

  const usable_gib = gpu.usable_gib;
  const headroom_gib = usable_gib - peak_gib;
  const host_ram_gib = computeHostRamGib(cfg, ditCoreFull, adalnFull, extraFull, teBaseFull, vae_weights, perReplicaGpus);

  return {
    peak_gib,
    usable_gib,
    headroom_gib,
    oom: peak_gib > usable_gib,
    oom_margin_pct: (headroom_gib / usable_gib) * 100,
    dominant_stage,
    host_ram_gib,
    breakdown,
  };
}

function computeHostRamGib(cfg, ditCoreFull, adalnFull, extraFull, teBaseFull, vaeWeights, perReplicaGpus) {
  const fullModelGib = (ditCoreFull + (cfg.adaln_online ? 0.8 : adalnFull) + extraFull) * (cfg.dual_partition ? 2 : 1) + teBaseFull + vaeWeights;
  const localRanks = Math.min(cfg.total_gpus, 8);
  // Base Python/CUDA host memory per rank + shared weight staging
  let hostRam = 14.0 + localRanks * 4.5 + 0.35 * fullModelGib;
  if (cfg.offload_mode === 'O1_te_offload') {
    hostRam += teBaseFull * Math.min(cfg.dp, 2) * 1.15;
  } else if (cfg.offload_mode === 'O2_layerwise_dlo') {
    const offloadedFrac = 1.0 - (cfg.resident_layers / ARCH_CONSTANTS.num_layers);
    const ditOffloaded = (ditCoreFull + extraFull) * offloadedFrac;
    hostRam += (teBaseFull + ditOffloaded * Math.max(1, localRanks / perReplicaGpus)) * 1.20;
  } else if (cfg.offload_mode === 'O4_module_cpu_offload') {
    hostRam += fullModelGib * Math.min(cfg.dp, 2) * 1.25;
  }
  return hostRam;
}

/**
 * Compute Roofline + Communication + Offload performance model.
 */
function computePerf(cfg, gpu, model, attn, tokens, perfCal, calibrationData) {
  const D = ARCH_CONSTANTS.hidden_size;
  const A = ARCH_CONSTANTS.attention_inner_dim;
  const F = ARCH_CONSTANTS.ffn_intermediate_size;
  const L = ARCH_CONSTANTS.num_layers;

  const perReplicaGpus = Math.max(1, Math.floor(cfg.total_gpus / cfg.dp));
  const sp = Math.max(1, cfg.ulysses * cfg.ring * cfg.allgather_kv);
  const N = tokens.N_total;
  const bActive = cfg.concurrency_mode === 'vllm_step_cobatch' ? cfg.concurrency : 1;

  // Effective NFE (Calibrated on GB200-E & SGLang/vLLM anchors:
  //   SGLang Cache-DiT conservative: ~0.43x NFE dense (2.32x speedup), ~0.52x stacked with SubBlock;
  //   vLLM-Omni Cache-DiT quality=high: ~0.74x NFE (1.35x speedup))
  let cacheNfeMult = 1.0;
  if (cfg.cache_dit) {
    if (cfg.engine === 'sglang') {
      cacheNfeMult = attn.is_sparse ? 0.54 : 0.43;
    } else {
      cacheNfeMult = 0.74;
    }
  }
  const effectiveNfe = cfg.cache_dit ? Math.max(2, model.nfe * cacheNfeMult) : model.nfe;

  // 1. Exact per-layer FLOPs (in TFLOPs, 10^12)
  let attnFlopPerLayerT = (4 * N * N * A) / 1e12;
  const qkvoFlopPerLayerT = (8 * N * D * A) / 1e12;
  const ffnFlopPerLayerT = (6 * N * D * F) / 1e12;
  const linearFlopPerLayerT = qkvoFlopPerLayerT + ffnFlopPerLayerT;

  // Apply attention sparsity / linear complexity model
  let attnFactor = attn.attn_compute_factor ?? 1.0;
  if (attn.id === 'trtllm_skip_softmax' && cfg.engine === 'sglang') {
    // SGLang Skip-Softmax disables pipelined Ulysses exchange and incurs fallback overhead (GB200-E measured 0.93x vs dense)
    attnFactor = 1.12;
  } else if (attn.id === 'vsa_h3') {
    const spRate = model.vsa_sparsity ?? 0.90;
    // 90% VSA-64 empirical factor ~0.27; 80% VSA-64 ~0.36
    attnFactor = spRate >= 0.88 ? 0.27 : 0.36;
  } else if (attn.is_linear_complexity) {
    // VDN Hybrid: local window + linear DeltaNet => O(N * W_eff) instead of O(N^2)
    const wEff = attn.window_tokens_equiv ?? 16384;
    attnFactor = Math.min(0.85, wEff / Math.max(N, 1));
  }

  // VDN extra DeltaNet branch linear projections (~12% extra linear FLOPs)
  const linearExtraMult = model.family === 'vdn' ? 1.12 : 1.0;
  // LoRA adapter adds tiny overhead (~2%)
  const loraMult = model.lora_repo ? 1.02 : 1.0;

  const totalAttnTflop = attnFlopPerLayerT * attnFactor * L * effectiveNfe * bActive;
  const totalLinearTflop = linearFlopPerLayerT * linearExtraMult * loraMult * L * effectiveNfe * bActive;

  // 2. Effective TFLOPS per GPU from architecture MFU table
  const mfuTable = (perfCal.arch_mfu && perfCal.arch_mfu[gpu.mfu_profile]) || perfCal.arch_mfu.sm_100;
  const engineEff = (perfCal.engine_efficiency && perfCal.engine_efficiency[cfg.engine]) || 1.0;

  // Attention runs in BF16 (or FP8 for sage_sol / trtllm_sage_skip / sm_120 fp8_fa)
  let attnPeakTflops = gpu.tflops_bf16;
  let attnMfu = mfuTable.attn_bf16;
  if (attn.id === 'sage_sol' || attn.id === 'trtllm_sage_skip') {
    attnPeakTflops = gpu.tflops_fp8;
    attnMfu = mfuTable.attn_bf16 * 0.72;
  } else if (attn.is_linear_complexity && cfg.precision === 'fp8') {
    // VDN hybrid in MXFP8 accelerates Q/K/V/DeltaNet matmuls
    attnPeakTflops = gpu.tflops_bf16 * 1.15;
  }

  // Slight attention efficiency dip at very long sequences (>60K) on high-TFLOPS GPUs due to softmax/register pressure
  const longSeqSensitivity = gpu.mfu_profile === 'sm_90_h20' ? 0.02 : 0.16;
  const longSeqFactor = N > 60000 ? (1.0 / (1.0 + longSeqSensitivity * ((N - 60000) / 50000))) : 1.0;
  const effAttnTflopsPerGpu = Math.max(1.0, attnPeakTflops * attnMfu * engineEff * longSeqFactor);

  // Linear GEMMs precision scaling
  let linearPeakTflops = gpu.tflops_bf16;
  let linearMfu = mfuTable.linear_bf16;
  if (cfg.precision === 'fp8') {
    linearPeakTflops = gpu.tflops_fp8;
    linearMfu = mfuTable.linear_fp8;
  } else if (cfg.precision === 'convrot_int8') {
    linearPeakTflops = gpu.tops_int8;
    linearMfu = mfuTable.linear_int8;
  } else if (cfg.precision === 'nvfp4_qad') {
    linearPeakTflops = gpu.tflops_fp4 > 0 ? gpu.tflops_fp4 : gpu.tflops_fp8;
    linearMfu = mfuTable.linear_fp4 > 0 ? mfuTable.linear_fp4 : mfuTable.linear_fp8;
  }

  // Memory-bandwidth roofline floor for linear weights (matters when N_local is small on high-TFLOPS GPUs)
  const weightBytesPerParam = PRECISION_MODES[cfg.precision].bytes_per_param;
  const linearWeightBytesPerLayer = (4 * D * A + 3 * D * F) * weightBytesPerParam / cfg.tp;
  const bwTimeLinearPerLayerS = linearWeightBytesPerLayer / (gpu.mem_bw_tb_s * 1e12 * 0.78);
  const computeTimeLinearPerLayerS = (linearFlopPerLayerT * linearExtraMult * loraMult * bActive / perReplicaGpus)
    / Math.max(1.0, linearPeakTflops * linearMfu * engineEff);

  const linearTimeS = Math.max(computeTimeLinearPerLayerS, bwTimeLinearPerLayerS) * L * effectiveNfe;
  const attnTimeS = totalAttnTflop / (perReplicaGpus * effAttnTflopsPerGpu);

  // Sparse routing / block selection overhead (sublinear scaling with N_local for block-pooled indices)
  const routingScale = Math.pow(Math.max(0.25, (N / sp) / 38000), 0.55);
  const routingOverheadS = ((attn.routing_overhead_ms_per_layer_per_step || 0) * 1e-3) * routingScale * L * effectiveNfe * bActive;

  // Step-execution co-batching overhead penalty on vLLM (2xH100 C=4 empirical: -4% throughput)
  const cobatchEfficiencyPenalty = (cfg.concurrency_mode === 'vllm_step_cobatch' && bActive > 1)
    ? (1.0 + 0.045 * Math.log2(bActive))
    : 1.0;

  // Step-level kernel launch & sync overhead
  const syncTable = perfCal.step_sync_overhead_ms_per_step || { single_gpu: 8, multi_gpu_nvlink: 18, multi_gpu_pcie: 42, cross_node_rdma: 90 };
  let syncMs = syncTable.single_gpu;
  if (perReplicaGpus > 1) {
    if (cfg.nnodes > 1) syncMs = syncTable.cross_node_rdma;
    else if (!gpu.has_nvlink) syncMs = syncTable.multi_gpu_pcie;
    else syncMs = syncTable.multi_gpu_nvlink;
  }
  const syncOverheadS = (syncMs * 1e-3) * effectiveNfe;

  // FastH3 4-step runs with slightly higher per-request scheduler/dispatch overhead amortized over only 4 steps
  const fewStepDispatchS = model.nfe <= 4 ? 2.2 : 0.0;

  const denoise_compute = (attnTimeS + linearTimeS + routingOverheadS) * cobatchEfficiencyPenalty + syncOverheadS + fewStepDispatchS;

  // 3. Communication Model (TP AllReduce + Ulysses All-to-All + Ring/AG-KV + FSDP/HSDP)
  const commEffMap = perfCal.comm_efficiency || {};
  let intraEffBwGbS = gpu.intra_uni_gb_s * 0.85;
  if (gpu.has_nvlink) {
    const eff = commEffMap[gpu.nvlink_gen] ?? 0.85;
    intraEffBwGbS = gpu.intra_uni_gb_s * eff;
  } else {
    intraEffBwGbS = cfg.pcie_topology === 'switch'
      ? (gpu.pcie_switch_eff_gb_s ?? 52.0)
      : (gpu.pcie_cross_root_eff_gb_s ?? 30.0);
  }

  let crossNodeEffBwGbS = INTERCONNECTS.rdma_400g_8rail.eff_per_gpu_uni_gb_s;
  if (cfg.interconnect === 'rdma_400g_shared') {
    crossNodeEffBwGbS = INTERCONNECTS.rdma_400g_shared.eff_per_gpu_uni_gb_s;
  }

  const nLocal = N / sp;
  const actBytesPerElem = 2.0; // BF16 activations across collectives
  let commPerStepS = 0.0;

  // TP AllReduce: 2 AllReduces per layer (post-attn O-proj, post-FFN down-proj)
  if (cfg.tp > 1) {
    const tpBytesPerLayer = 2 * 2 * ((cfg.tp - 1) / cfg.tp) * nLocal * D * actBytesPerElem * bActive;
    const tpBw = cfg.tp <= 8 ? intraEffBwGbS : crossNodeEffBwGbS;
    // Slight congestion if Ulysses runs concurrently on PCIe
    const pcieContention = (!gpu.has_nvlink && cfg.ulysses > 1) ? 0.85 : 1.0;
    commPerStepS += (tpBytesPerLayer * L) / (tpBw * pcieContention * 1e9);
  }

  // Ulysses All-to-All: 4 All-to-Alls (Q, K, V before attn, O after attn)
  if (cfg.ulysses > 1) {
    const headDimLocal = A / cfg.tp;
    const uBytesPerLayer = 4 * ((cfg.ulysses - 1) / cfg.ulysses) * nLocal * headDimLocal * actBytesPerElem * bActive;
    const uBw = (cfg.tp * cfg.ulysses) <= 8 ? intraEffBwGbS : crossNodeEffBwGbS;
    commPerStepS += (uBytesPerLayer * L) / (uBw * 1e9);
  }

  // Ring SP / AllGather-KV (cross-node when nnodes > 1)
  if (cfg.ring > 1) {
    // Ring sends K & V blocks (ring - 1) times per layer; partially overlapped with attention compute
    const kvBytesPerLayer = 2 * ((cfg.ring - 1) / cfg.ring) * nLocal * (A / cfg.tp) * actBytesPerElem * bActive;
    const ringBw = cfg.nnodes > 1 ? crossNodeEffBwGbS : intraEffBwGbS;
    const rawRingS = (kvBytesPerLayer * L) / (ringBw * 1e9);
    // Ring overlaps up to ~70% with attention compute if compute >= comm
    const attnPerStepS = attnTimeS / effectiveNfe;
    commPerStepS += Math.max(0.15 * rawRingS, rawRingS - 0.70 * attnPerStepS);
  }
  if (cfg.allgather_kv > 1) {
    const agBytesPerLayer = 2 * ((cfg.allgather_kv - 1) / cfg.allgather_kv) * nLocal * (A / cfg.tp) * actBytesPerElem * bActive;
    const agBw = cfg.nnodes > 1 ? crossNodeEffBwGbS : intraEffBwGbS;
    commPerStepS += (agBytesPerLayer * L) / (agBw * 1e9);
  }

  // FSDP / HSDP parameter all-gather overhead (partially prefetched/overlapped)
  if (cfg.fsdp_hsdp && perReplicaGpus > 1) {
    const shardedFrac = cfg.engine === 'vllm_omni' ? (cfg.hsdp_shard_layers / L) : 1.0;
    const ditBytesTotal = (ARCH_CONSTANTS.weights_gib.dit_core_bf16 * (weightBytesPerParam / 2.0) * (1024 ** 3)) * shardedFrac;
    const fsdpBw = cfg.nnodes > 1 ? crossNodeEffBwGbS : intraEffBwGbS;
    const rawAgS = ((perReplicaGpus - 1) / perReplicaGpus) * ditBytesTotal / (fsdpBw * 1e9);
    const exposedFrac = gpu.has_nvlink ? 0.18 : 0.45;
    commPerStepS += rawAgS * exposedFrac;
  }

  const denoise_comm = commPerStepS * effectiveNfe;

  // 4. Offload / Host-PCIe Stall Model
  const h2dBwGbS = gpu.pcie_h2d_gb_s ?? 50.0;
  let offload_stall = 0.0;
  if (cfg.offload_mode === 'O1_te_offload') {
    // Text encoder streams once per request (~48 GiB / 50 GB/s, ~40% exposed after overlap)
    const teGib = cfg.quantize_text_encoder && cfg.precision !== 'bf16' ? 24.0 : 48.0;
    offload_stall = (teGib * 1.0737 / h2dBwGbS) * 0.45;
  } else if (cfg.offload_mode === 'O2_layerwise_dlo') {
    const streamedLayers = ARCH_CONSTANTS.num_layers - cfg.resident_layers;
    const ditWeightGb = (ARCH_CONSTANTS.weights_gib.dit_core_bf16 * (weightBytesPerParam / 2.0) / cfg.tp) * 1.0737;
    const perLayerTransferS = (ditWeightGb / L) / h2dBwGbS;
    const perLayerComputeS = (denoise_compute / effectiveNfe) / L;
    // Double-buffered prefetch hides up to ~85% of transfer if compute >= transfer
    const exposedPerLayerS = Math.max(0.08 * perLayerTransferS, perLayerTransferS - 0.85 * perLayerComputeS);
    const teStreamS = (48.0 * 1.0737 / h2dBwGbS) * 0.45;
    offload_stall = teStreamS + exposedPerLayerS * streamedLayers * effectiveNfe;
  } else if (cfg.offload_mode === 'O4_module_cpu_offload') {
    // Whole module swap once per stage (TE + DiT + VAE)
    const ditGb = (ARCH_CONSTANTS.weights_gib.dit_core_bf16 * (weightBytesPerParam / 2.0) + (cfg.adaln_online ? 0.8 : 24.2 * (weightBytesPerParam / 2.0))) * 1.0737 / cfg.tp;
    offload_stall = (48.0 * 1.0737 + ditGb + 5.8 * 1.0737) / h2dBwGbS;
  }

  // 5. Non-DiT Stages: Text Encode, Video+Audio VAE Decode, Mux
  const nonDitBase = perfCal.non_dit_base_s_at_b200_768p_5s || { encode_s: 1.15, vae_decode_s: 2.40, mux_overhead_s: 0.45 };
  // Scale compute-bound non-DiT stages smoothly relative to B200 (2250 TFLOPS, 8 TB/s)
  const b200ComputeRatio = Math.pow(2250.0 / gpu.tflops_bf16, 0.52);
  const b200BwRatio = Math.pow(8.0 / gpu.mem_bw_tb_s, 0.48);
  const gpuSlowdown = 0.55 * b200ComputeRatio + 0.45 * b200BwRatio;

  const teParallelDiv = cfg.encoder_fold ? Math.pow(Math.min(perReplicaGpus, 8), 0.65) : 1.0;
  const encode = (nonDitBase.encode_s * gpuSlowdown * (0.7 + 0.3 * (tokens.N_txt / 256)) * bActive) / teParallelDiv;

  let vae_decode = 0.18 * (tokens.duration_sec / 5.0); // Audio VAE baseline
  if (!model.skips_video_vae) {
    const pixelRatio = (tokens.F_aligned * tokens.width * tokens.height) / (124 * 1344 * 768);
    const vaeNvfp4Gain = (cfg.precision === 'nvfp4_qad' && model.supports_nvfp4_vae) ? 0.68 : 1.0;
    // Multi-GPU engines automatically distribute temporal/spatial VAE tiles across available replica GPUs
    const effectiveVaeWorkers = Math.max(cfg.vae_patch_parallel, Math.min(perReplicaGpus, 8));
    const vaeParDiv = Math.pow(effectiveVaeWorkers, 0.78);
    vae_decode += (nonDitBase.vae_decode_s * gpuSlowdown * pixelRatio * vaeNvfp4Gain * bActive) / vaeParDiv;
  }

  const mux = nonDitBase.mux_overhead_s * (0.5 + 0.5 * (tokens.duration_sec / 5.0)) * bActive;

  // 6. Aggregate E2E Latency & Throughput
  const singleReplicaE2eS = encode + denoise_compute + denoise_comm + offload_stall + vae_decode + mux;
  const denoiseTotalS = denoise_compute + denoise_comm + offload_stall;

  let e2e_latency_s = singleReplicaE2eS;
  let total_fps = (tokens.F_aligned * bActive * cfg.dp) / singleReplicaE2eS;

  if (cfg.concurrency_mode === 'fifo_queue' && cfg.concurrency > cfg.dp) {
    // Average wait + service latency under saturated FIFO queue of depth C across dp replicas
    const batches = Math.ceil(cfg.concurrency / cfg.dp);
    e2e_latency_s = singleReplicaE2eS * ((batches + 1) / 2);
    total_fps = (tokens.F_aligned * cfg.dp) / singleReplicaE2eS;
  } else if (cfg.concurrency_mode === 'dp_replicas') {
    const activeReplicas = Math.min(cfg.dp, cfg.concurrency);
    const queueWaves = Math.ceil(cfg.concurrency / cfg.dp);
    e2e_latency_s = singleReplicaE2eS * ((queueWaves + 1) / 2);
    total_fps = (tokens.F_aligned * activeReplicas) / singleReplicaE2eS;
  } else if (cfg.concurrency_mode === 'vllm_step_cobatch') {
    e2e_latency_s = singleReplicaE2eS;
    total_fps = (tokens.F_aligned * bActive * cfg.dp) / singleReplicaE2eS;
  }

  const per_gpu_fps = total_fps / cfg.total_gpus;
  const denoise_fps = (tokens.F_aligned * bActive * cfg.dp) / Math.max(0.001, denoiseTotalS);
  const vsec_per_gpu_hr = (per_gpu_fps / ARCH_CONSTANTS.video_fps) * 3600;

  // Bottleneck diagnosis
  let bottleneck = 'Compute (DiT Tensor Cores)';
  const commShare = denoise_comm / singleReplicaE2eS;
  const offloadShare = offload_stall / singleReplicaE2eS;
  const vaeShare = vae_decode / singleReplicaE2eS;
  if (offloadShare >= 0.22) {
    bottleneck = 'Host-PCIe Offload';
  } else if (commShare >= 0.22) {
    bottleneck = cfg.nnodes > 1 ? 'Comm (Cross-Node 400G RDMA)' : (!gpu.has_nvlink ? 'Comm (PCIe Gen5 P2P)' : 'Comm (NVLink)');
  } else if (vaeShare >= 0.35) {
    bottleneck = 'Video VAE Decode';
  } else if (bwTimeLinearPerLayerS > computeTimeLinearPerLayerS && (linearTimeS / Math.max(0.001, denoise_compute)) > 0.45) {
    bottleneck = 'Memory-BW (HBM/GDDR)';
  }

  // Check if calibration dataset contains matching anchors for this GPU/model
  const records = (calibrationData && Array.isArray(calibrationData.records)) ? calibrationData.records : [];
  const matchingAnchors = records.filter((r) => r.config && r.config.gpu_id === cfg.gpu_id && r.config.model_id === cfg.model_id);

  return {
    e2e_latency_s,
    single_request_latency_s: singleReplicaE2eS,
    total_fps,
    per_gpu_fps,
    denoise_fps,
    vsec_per_gpu_hr,
    stage_s: {
      encode,
      denoise_compute,
      denoise_comm,
      offload_stall,
      vae_decode,
      mux,
    },
    bottleneck,
    calibrated_from_anchors: matchingAnchors.length > 0,
    matching_anchor_count: matchingAnchors.length,
  };
}

/**
 * Generate ready-to-run SGLang Diffusion, vLLM-Omni, or Spark-H3 CLI command.
 */
export function buildCliCommand(cfg) {
  const gpu = getGpu(cfg.gpu_id) || GPUS.b200_180g;
  const model = MODELS[cfg.model_id] || MODELS.h3_base;
  const attn = ATTENTION_BACKENDS[cfg.attention] || ATTENTION_BACKENDS.dense;
  const prec = PRECISION_MODES[cfg.precision] || PRECISION_MODES.bf16;

  const repoPath = (cfg.precision === 'nvfp4_qad' && model.nvfp4_hf_repo) ? model.nvfp4_hf_repo : model.hf_repo;

  if (cfg.engine === 'spark_h3_standalone' || attn.is_spark_h3) {
    return [
      'python3 third_party/Spark-H3/inference.py',
      `--model-path ${repoPath}`,
      attn.standalone_flag || '--sparse-density 0.20',
      `--num-inference-steps ${model.nfe}`,
      `--width ${cfg.width} --height ${cfg.height} --duration ${cfg.duration_sec}`,
    ].join(' \\\n  ');
  }

  if (cfg.engine === 'sglang') {
    const parts = [
      `sglang serve --model-path ${repoPath}`,
      model.hf_revision && model.hf_revision !== 'main' ? `--revision ${model.hf_revision}` : null,
      model.subfolder ? `--subfolder ${model.subfolder}` : null,
      model.lora_repo ? `--lora-path ${model.lora_repo}` : null,
      (cfg.precision === 'nvfp4_qad' && model.nvfp4_vae_repo) ? `--vae-path ${model.nvfp4_vae_repo}` : null,
      `--num-gpus ${cfg.total_gpus}`,
      cfg.nnodes > 1 ? `--nnodes ${cfg.nnodes} --node-rank $NODE_RANK --dist-init-addr $MASTER_ADDR:29500` : null,
      cfg.dp > 1 ? `--dp-size ${cfg.dp}` : null,
      cfg.tp > 1 ? `--tp-size ${cfg.tp}` : null,
      cfg.ulysses > 1 ? `--ulysses-degree ${cfg.ulysses}` : null,
      cfg.ring > 1 ? `--ring-degree ${cfg.ring}` : null,
      cfg.fsdp_hsdp ? '--use-fsdp-inference' : null,
      `--encoder-parallel ${cfg.encoder_fold ? 'auto' : 'replicate'}`,
      cfg.adaln_online ? '--minimax-h3-adaln-online' : null,
      prec.sglang_flag(gpu) || null,
      attn.sglang_flag || '--attention-backend fa',
      cfg.offload_mode === 'O1_te_offload' ? '--layerwise-offload-components text_encoder' : null,
      cfg.offload_mode === 'O2_layerwise_dlo'
        ? `--layerwise-offload-components dit,text_encoder --dit-layerwise-resident-layers ${cfg.resident_layers}`
        : null,
      cfg.offload_mode === 'O4_module_cpu_offload' ? '--dit-cpu-offload' : null,
      cfg.cache_dit ? '--enable-cache-dit --cache-dit-preset conservative' : null,
      `--num-inference-steps ${model.nfe} --guidance-scale 1.0`,
    ].filter(Boolean);
    return parts.join(' \\\n  ');
  }

  // vLLM-Omni
  const perReplicaGpus = Math.max(1, Math.floor(cfg.total_gpus / cfg.dp));
  const teTp = cfg.encoder_fold ? Math.min(perReplicaGpus, 8) : 1;
  const parts = [
    `vllm serve ${repoPath}`,
    model.hf_revision && model.hf_revision !== 'main' ? `--revision ${model.hf_revision}` : null,
    model.lora_repo ? `--enable-lora --lora-modules adapter=${model.lora_repo}` : null,
    cfg.tp > 1 ? `--tensor-parallel-size ${cfg.tp}` : null,
    cfg.ulysses > 1 ? `--usp ${cfg.ulysses}` : null,
    cfg.ring > 1 ? `--ring ${cfg.ring}` : null,
    cfg.allgather_kv > 1 ? `--allgather-degree ${cfg.allgather_kv}` : null,
    cfg.fsdp_hsdp
      ? (cfg.hsdp_shard_layers < 50 ? `--use-hsdp --hsdp-shard-layers ${cfg.hsdp_shard_layers}` : '--use-hsdp')
      : null,
    teTp > 1 ? `--text-encoder-tp-size ${teTp}` : null,
    cfg.vae_patch_parallel > 1 ? `--vae-patch-parallel-size ${cfg.vae_patch_parallel}` : null,
    prec.vllm_flag(gpu) || null,
    attn.vllm_flag || '--diffusion-attention-backend FLASH_ATTN',
    cfg.offload_mode === 'O1_te_offload'
      ? `--diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}'`
      : null,
    cfg.offload_mode === 'O2_layerwise_dlo'
      ? `--enable-distributed-layerwise-offload --dlo-resident-layers ${cfg.resident_layers}`
      : null,
    cfg.offload_mode === 'O4_module_cpu_offload' ? '--enable-cpu-offload' : null,
    cfg.cache_dit ? '--cache-backend cache_dit' : null,
    cfg.concurrency_mode === 'vllm_step_cobatch'
      ? `--step-execution --max-num-seqs ${cfg.concurrency}`
      : '--max-num-seqs 1',
    cfg.dp > 1 ? `# Deploy YAML: num_replicas=${cfg.dp}` : null,
  ].filter(Boolean);
  return parts.join(' \\\n  ');
}

/**
 * Main evaluation entry point.
 */
export function evaluateConfig(rawCfg, calibrationData = DEFAULT_CALIBRATION) {
  const cfg = normalizeConfig(rawCfg);
  const gpu = getGpu(cfg.gpu_id) || GPUS.b200_180g;
  const model = MODELS[cfg.model_id] || MODELS.h3_base;
  const attn = ATTENTION_BACKENDS[cfg.attention] || ATTENTION_BACKENDS.dense;

  const calRoot = (calibrationData && calibrationData.model_calibration)
    ? calibrationData.model_calibration
    : DEFAULT_CALIBRATION.model_calibration;
  const vramCal = (calRoot.vram && calRoot.vram[cfg.engine]) || DEFAULT_CALIBRATION.model_calibration.vram.sglang;
  const perfCal = calRoot.perf || DEFAULT_CALIBRATION.model_calibration.perf;

  const tokens = computeTokens(
    cfg.width,
    cfg.height,
    cfg.duration_sec,
    cfg.prompt_tokens,
    cfg.modality,
    { ref_frames: cfg.ref_frames, ref_audio_sec: cfg.ref_audio_sec },
  );

  const validation = validateConfig(cfg);
  const vram = computeVram(cfg, gpu, model, tokens, vramCal);
  const perf = computePerf(cfg, gpu, model, attn, tokens, perfCal, calibrationData);
  const cli_command = buildCliCommand(cfg);

  return {
    config: cfg,
    tokens,
    vram,
    perf,
    cli_command,
    validation,
  };
}

/**
 * Adapt parallel topology cleanly for a target GPU count during GPU scaling sweeps
 * or fixed-pool DP concurrency sweeps.
 */
function adaptParallelismForGpus(baseCfg, targetTotalGpus, targetDp = 1) {
  const perReplica = Math.max(1, Math.floor(targetTotalGpus / targetDp));
  const nnodes = Math.max(1, Math.ceil(targetTotalGpus / 8));
  const isVllmVdn = baseCfg.engine === 'vllm_omni' && (baseCfg.model_id === 'vdn_50s' || baseCfg.model_id === 'vdn_8s' || baseCfg.attention === 'vdn_hybrid');

  let tp = 1;
  let ulysses = 1;
  let ring = 1;
  let allgather_kv = 1;

  if (isVllmVdn) {
    // vLLM VDN supports TP only
    tp = Math.min(8, perReplica);
    ulysses = 1;
  } else if (perReplica <= 8) {
    // Preserve user TP intent if it fits inside perReplica
    const desiredTp = [1, 2, 4, 8].includes(baseCfg.tp) ? baseCfg.tp : 1;
    tp = (desiredTp <= perReplica && perReplica % desiredTp === 0) ? desiredTp : 1;
    ulysses = Math.max(1, Math.floor(perReplica / tp));
  } else {
    // Cross-node (>8 GPUs): intra-node U8 + cross-node Ring (or AG-KV on vLLM)
    tp = 1;
    ulysses = 8;
    const crossNodes = Math.max(1, Math.floor(perReplica / 8));
    if (baseCfg.engine === 'vllm_omni' && baseCfg.allgather_kv > 1) {
      allgather_kv = crossNodes;
    } else {
      ring = crossNodes;
    }
  }

  const interconnect = nnodes > 1
    ? (baseCfg.interconnect === 'rdma_400g_shared' ? 'rdma_400g_shared' : 'rdma_400g_8rail')
    : 'intra_nvlink';

  // Cross-node disables encoder_fold by default
  const encoder_fold = nnodes > 1 ? false : baseCfg.encoder_fold;

  // If crossing to 16 GPUs with Ring/AG-KV on a sparse attention backend, auto-switch attention to dense for curve continuity and mark note
  const attnObj = ATTENTION_BACKENDS[baseCfg.attention];
  const needsDenseCrossNode = (ring > 1 || allgather_kv > 1) && attnObj && attnObj.is_sparse;

  return {
    ...baseCfg,
    total_gpus: targetTotalGpus,
    dp: targetDp,
    tp,
    ulysses,
    ring,
    allgather_kv,
    interconnect,
    encoder_fold,
    attention: needsDenseCrossNode ? 'dense' : baseCfg.attention,
    vae_patch_parallel: Math.min(perReplica, 4),
    _cross_node_dense_fallback: needsDenseCrossNode,
  };
}

/**
 * Generate all 4 interactive curve datasets (VRAM + frame/s pairs):
 *   1. Concurrency sweep: C = [1, 2, 4, 6, 8, 12, 16]
 *   2. Duration sweep:    T = [4, 5, 6, 8, 10, 12, 14.375, 15, 18, 20] s
 *   3. Resolution sweep:  [480p, 544p, 768p, 1080p, 2K]
 *   4. GPU scaling sweep: [2, 4, 8, 16] (+ 1 if includeSingleGpuAnchor)
 */
export function generateCurves(rawCfg, calibrationData = DEFAULT_CALIBRATION, options = {}) {
  const baseCfg = normalizeConfig(rawCfg);
  const includeSingleGpuAnchor = Boolean(options.includeSingleGpuAnchor ?? rawCfg.includeSingleGpuAnchor ?? false);

  // 1. Concurrency curve: C = [1, 2, 4, 6, 8, 12, 16]
  const concurrencyLevels = [1, 2, 4, 6, 8, 12, 16];
  const vram_vs_concurrency = [];
  const fps_vs_concurrency = [];

  for (const C of concurrencyLevels) {
    let sweepCfg;
    if (baseCfg.concurrency_mode === 'dp_replicas') {
      // Fixed GPU pool split into replicas: choose largest power-of-2 DP <= min(C, total_gpus)
      let dp = 1;
      while (dp * 2 <= Math.min(C, baseCfg.total_gpus) && baseCfg.total_gpus % (dp * 2) === 0) {
        dp *= 2;
      }
      sweepCfg = {
        ...adaptParallelismForGpus(baseCfg, baseCfg.total_gpus, dp),
        concurrency: C,
        concurrency_mode: 'dp_replicas',
      };
    } else {
      sweepCfg = {
        ...baseCfg,
        concurrency: C,
        concurrency_mode: baseCfg.concurrency_mode,
      };
    }
    const res = evaluateConfig(sweepCfg, calibrationData);
    const meta = {
      x: C,
      label: `C=${C}`,
      concurrency: C,
      mode: sweepCfg.concurrency_mode,
      dp: sweepCfg.dp,
      per_replica_gpus: Math.floor(sweepCfg.total_gpus / sweepCfg.dp),
      topology: `DP${sweepCfg.dp}×TP${sweepCfg.tp}×U${sweepCfg.ulysses}${sweepCfg.ring > 1 ? `×R${sweepCfg.ring}` : ''}`,
      oom: res.vram.oom,
      usable_gib: res.vram.usable_gib,
    };
    vram_vs_concurrency.push({ ...meta, y: res.vram.peak_gib, vram_gib: res.vram.peak_gib, headroom_gib: res.vram.headroom_gib });
    fps_vs_concurrency.push({
      ...meta,
      y: res.perf.total_fps,
      total_fps: res.perf.total_fps,
      per_gpu_fps: res.perf.per_gpu_fps,
      e2e_latency_s: res.perf.e2e_latency_s,
    });
  }

  // 2. Duration curve: [4, 5, 6, 8, 10, 12, 14.375, 15, 18, 20] s
  const durations = [4, 5, 6, 8, 10, 12, 14.375, 15, 18, 20];
  const vram_vs_duration = [];
  const fps_vs_duration = [];

  for (const dur of durations) {
    const res = evaluateConfig({ ...baseCfg, duration_sec: dur }, calibrationData);
    const meta = {
      x: dur,
      label: `${dur}s`,
      duration_sec: dur,
      F_aligned: res.tokens.F_aligned,
      F_lat: res.tokens.F_lat,
      N_total: res.tokens.N_total,
      attn_flops_share: res.tokens.attn_flops_share,
      oom: res.vram.oom,
      usable_gib: res.vram.usable_gib,
    };
    vram_vs_duration.push({ ...meta, y: res.vram.peak_gib, vram_gib: res.vram.peak_gib, headroom_gib: res.vram.headroom_gib });
    fps_vs_duration.push({
      ...meta,
      y: res.perf.total_fps,
      total_fps: res.perf.total_fps,
      per_gpu_fps: res.perf.per_gpu_fps,
      e2e_latency_s: res.perf.e2e_latency_s,
    });
  }

  // 3. Resolution curve: [480p, 544p, 768p, 1080p, 2K]
  const vram_vs_resolution = [];
  const fps_vs_resolution = [];

  for (const preset of RESOLUTION_PRESETS) {
    const res = evaluateConfig({ ...baseCfg, width: preset.width, height: preset.height }, calibrationData);
    const meta = {
      x: preset.id,
      label: preset.label,
      width: preset.width,
      height: preset.height,
      F_aligned: res.tokens.F_aligned,
      F_lat: res.tokens.F_lat,
      N_total: res.tokens.N_total,
      attn_flops_share: res.tokens.attn_flops_share,
      oom: res.vram.oom,
      usable_gib: res.vram.usable_gib,
    };
    vram_vs_resolution.push({ ...meta, y: res.vram.peak_gib, vram_gib: res.vram.peak_gib, headroom_gib: res.vram.headroom_gib });
    fps_vs_resolution.push({
      ...meta,
      y: res.perf.total_fps,
      total_fps: res.perf.total_fps,
      per_gpu_fps: res.perf.per_gpu_fps,
      e2e_latency_s: res.perf.e2e_latency_s,
    });
  }

  // 4. GPU scaling curve: [2, 4, 8, 16] (+ 1 if includeSingleGpuAnchor)
  const gpuCounts = includeSingleGpuAnchor ? [1, 2, 4, 8, 16] : [2, 4, 8, 16];
  const vram_vs_gpus = [];
  const fps_vs_gpus = [];

  for (const g of gpuCounts) {
    const adapted = adaptParallelismForGpus(baseCfg, g, 1);
    const res = evaluateConfig(adapted, calibrationData);
    const isCrossNode = g > 8;
    const meta = {
      x: g,
      label: `${g}× GPU`,
      total_gpus: g,
      nnodes: Math.ceil(g / 8),
      cross_node_rdma: isCrossNode,
      transition_marker: g === 16 ? '8→16 Cross-Node 400Gbps RDMA' : null,
      interconnect: adapted.interconnect,
      topology: `TP${adapted.tp}×U${adapted.ulysses}${adapted.ring > 1 ? `×Ring${adapted.ring}` : ''}${adapted.allgather_kv > 1 ? `×AG${adapted.allgather_kv}` : ''}`,
      cross_node_dense_fallback: Boolean(adapted._cross_node_dense_fallback),
      oom: res.vram.oom,
      usable_gib: res.vram.usable_gib,
    };
    vram_vs_gpus.push({ ...meta, y: res.vram.peak_gib, vram_gib: res.vram.peak_gib, headroom_gib: res.vram.headroom_gib });
    fps_vs_gpus.push({
      ...meta,
      y: res.perf.total_fps,
      total_fps: res.perf.total_fps,
      per_gpu_fps: res.perf.per_gpu_fps,
      e2e_latency_s: res.perf.e2e_latency_s,
    });
  }

  return {
    vram_vs_concurrency,
    fps_vs_concurrency,
    vram_vs_duration,
    fps_vs_duration,
    vram_vs_resolution,
    fps_vs_resolution,
    vram_vs_gpus,
    fps_vs_gpus,
  };
}

// Browser global compatibility for inline <script> builds
const H3Calc = {
  ARCH_CONSTANTS,
  GPUS,
  REFERENCE_GPUS,
  getGpu,
  INTERCONNECTS,
  MODELS,
  ATTENTION_BACKENDS,
  PRECISION_MODES,
  OFFLOAD_MODES,
  RESOLUTION_PRESETS,
  DEFAULT_CALIBRATION,
  computeTokens,
  normalizeConfig,
  validateConfig,
  evaluateConfig,
  buildCliCommand,
  generateCurves,
};

if (typeof globalThis !== 'undefined') {
  globalThis.H3Calc = H3Calc;
}

export default H3Calc;
