#!/usr/bin/env node
/**
 * Empirical Regression & Validation Test Suite for MiniMax H3 Analytical Model
 *
 * Run: node minimax-h3/calculator/verify_model.mjs
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  ARCH_CONSTANTS,
  GPUS,
  INTERCONNECTS,
  MODELS,
  ATTENTION_BACKENDS,
  PRECISION_MODES,
  OFFLOAD_MODES,
  computeTokens,
  validateConfig,
  evaluateConfig,
  generateCurves,
} from './h3_model.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const calPath = path.join(__dirname, 'calibration_data.json');
const calibrationData = JSON.parse(fs.readFileSync(calPath, 'utf-8'));

function pad(str, len, alignRight = false) {
  const s = String(str);
  if (s.length >= len) return s.slice(0, len);
  return alignRight ? ' '.repeat(len - s.length) + s : s + ' '.repeat(len - s.length);
}

function assertFinite(val, label) {
  assert.equal(typeof val, 'number', `${label} must be number`);
  assert.ok(Number.isFinite(val), `${label} must be finite (got ${val})`);
}

console.log('================================================================================');
console.log('MiniMax H3 Analytical Model Verification & Empirical Anchor Regression Suite');
console.log('================================================================================\n');

// -----------------------------------------------------------------------------
// 1. Token Formula Verification
// -----------------------------------------------------------------------------
console.log('[1/6] Exact Multimodal Token Formula Verification');
const tokenChecks = [
  { label: '480p  5.000s (864x480)',   w: 864,  h: 480,  t: 5.0,    F: 124, Flat: 37,  N: 15655 },
  { label: '768p  5.000s (1344x768)',  w: 1344, h: 768,  t: 5.0,    F: 124, Flat: 37,  N: 37966 },
  { label: '768p 10.000s (1344x768)',  w: 1344, h: 768,  t: 10.0,   F: 243, Flat: 72,  N: 73642 },
  { label: '768p 14.375s (1344x768)',  w: 1344, h: 768,  t: 14.375, F: 345, Flat: 102, N: 104222 },
  { label: '768p 15.000s (1344x768)',  w: 1344, h: 768,  t: 15.0,   F: 362, Flat: 107, N: 109318 },
  { label: '1080p 5.000s (1920x1088)', w: 1920, h: 1088, t: 5.0,    F: 124, Flat: 37,  N: 76150 },
  { label: '2K    5.000s (2560x1440)', w: 2560, h: 1440, t: 5.0,    F: 124, Flat: 37,  N: 133870 },
];

for (const tc of tokenChecks) {
  const res = computeTokens(tc.w, tc.h, tc.t, 256, 'T2VA');
  assert.equal(res.F_aligned, tc.F, `${tc.label}: F_aligned mismatch`);
  assert.equal(res.F_lat, tc.Flat, `${tc.label}: F_lat mismatch`);
  assert.equal(res.N_total, tc.N, `${tc.label}: N_total mismatch`);
  const expectedShare = tc.N / (tc.N + 26880);
  assert.ok(Math.abs(res.attn_flops_share - expectedShare) < 1e-9, `${tc.label}: attn_flops_share mismatch`);
  console.log(
    `  PASS  ${pad(tc.label, 27)} | F=${pad(res.F_aligned, 3, true)} | Flat=${pad(res.F_lat, 3, true)} | ` +
    `N_vid=${pad(res.N_vid, 6, true)} | N_aud=${pad(res.N_aud, 4, true)} | N_total=${pad(res.N_total, 6, true)} | ` +
    `Attn=${(res.attn_flops_share * 100).toFixed(1)}%`
  );
}

// Verify Ref2VA adds spatial reference tokens
const refRes = computeTokens(1344, 768, 5.0, 256, 'Ref2VA', { ref_frames: 2, ref_audio_sec: 3.0 });
assert.equal(refRes.N_ref, 2 * 24 * 42 + 2 * 120, 'Ref2VA N_ref mismatch');
assert.equal(refRes.N_total, 37966 + refRes.N_ref, 'Ref2VA N_total mismatch');
console.log(`  PASS  Ref2VA (+2 ref frames, 3s ref audio): N_ref=${refRes.N_ref}, N_total=${refRes.N_total}`);

// Explicit SGLang 8xB300 GiB unit-consistency proof
const teT2vaFull = ARCH_CONSTANTS.weights_gib.text_encoder_t2va_bf16;
const expectedEncFoldDiff = (7 / 8) * teT2vaFull;
const observedEncFoldDiff = 124.16 - 83.58;
assert.ok(Math.abs(expectedEncFoldDiff - observedEncFoldDiff) < 0.25, '8xB300 encoder_fold GiB diff check');
console.log(
  `  PASS  Unit proof (8xB300 enc=replicate - enc=fold): observed=${observedEncFoldDiff.toFixed(2)} GiB vs ` +
  `7/8 * ${teT2vaFull.toFixed(2)} GiB = ${expectedEncFoldDiff.toFixed(2)} GiB\n`
);

// -----------------------------------------------------------------------------
// 2. Calibration Dataset Completeness
// -----------------------------------------------------------------------------
console.log('[2/6] Calibration Dataset Schema & Anchor Count Check');
assert.ok(Array.isArray(calibrationData.records), 'calibration_data.json must have records array');
assert.ok(calibrationData.records.length >= 18, `Expected >= 18 public anchors, got ${calibrationData.records.length}`);
const vramAnchors = calibrationData.records.filter((r) => r.metrics && r.metrics.vram_gib != null);
const perfAnchors = calibrationData.records.filter((r) => r.metrics && r.metrics.e2e_latency_s != null);
console.log(`  PASS  Total records: ${calibrationData.records.length} (${vramAnchors.length} VRAM anchors, ${perfAnchors.length} throughput/latency anchors)\n`);

// -----------------------------------------------------------------------------
// 3. VRAM Anchor Empirical Regression
// -----------------------------------------------------------------------------
console.log('[3/6] VRAM Anchor Regression (Binary GiB)');
console.log(
  '  ' +
  pad('Anchor', 38) + ' | ' +
  pad('Measured', 10, true) + ' | ' +
  pad('Predicted', 10, true) + ' | ' +
  pad('Delta', 8, true) + ' | ' +
  pad('Error %', 8, true)
);
console.log('  ' + '-'.repeat(86));

const vramAbsPctErrors = [];
let maxVramErrPct = 0;
let maxVramErrAnchor = '';

for (const rec of vramAnchors) {
  const out = evaluateConfig(rec.config, calibrationData);
  assertFinite(out.vram.peak_gib, `${rec.id}.vram.peak_gib`);
  assertFinite(out.vram.host_ram_gib, `${rec.id}.vram.host_ram_gib`);

  // Verify breakdown sums cleanly to peak_gib
  const bSum = Object.values(out.vram.breakdown).reduce((acc, v) => {
    assertFinite(v, `${rec.id}.breakdown`);
    return acc + v;
  }, 0);
  assert.ok(Math.abs(bSum - out.vram.peak_gib) < 0.05, `${rec.id}: breakdown sum (${bSum}) != peak_gib (${out.vram.peak_gib})`);

  const meas = rec.metrics.vram_gib;
  const pred = out.vram.peak_gib;
  const delta = pred - meas;
  const pct = (delta / meas) * 100;
  const absPct = Math.abs(pct);
  vramAbsPctErrors.push(absPct);
  if (absPct > maxVramErrPct) {
    maxVramErrPct = absPct;
    maxVramErrAnchor = rec.id;
  }

  console.log(
    '  ' +
    pad(rec.id, 38) + ' | ' +
    pad(meas.toFixed(2) + ' GiB', 10, true) + ' | ' +
    pad(pred.toFixed(2) + ' GiB', 10, true) + ' | ' +
    pad((delta >= 0 ? '+' : '') + delta.toFixed(2), 8, true) + ' | ' +
    pad((pct >= 0 ? '+' : '') + pct.toFixed(2) + '%', 8, true)
  );
}

const vramMape = vramAbsPctErrors.reduce((a, b) => a + b, 0) / vramAbsPctErrors.length;
console.log('  ' + '-'.repeat(86));
console.log(`  VRAM MAPE: ${vramMape.toFixed(2)}% across ${vramAnchors.length} anchors (max abs error: ${maxVramErrPct.toFixed(2)}% on ${maxVramErrAnchor})`);
assert.ok(vramMape < 10.0, `VRAM MAPE (${vramMape.toFixed(2)}%) exceeded 10% threshold!`);
console.log('  PASS  VRAM regression MAPE < 10% and all breakdown sums exact.\n');

// -----------------------------------------------------------------------------
// 4. Throughput (frame/s) & E2E Latency Anchor Regression
// -----------------------------------------------------------------------------
console.log('[4/6] Throughput (frame/s) & E2E Latency Regression');
console.log(
  '  ' +
  pad('Anchor', 38) + ' | ' +
  pad('Meas fps (s)', 16, true) + ' | ' +
  pad('Pred fps (s)', 16, true) + ' | ' +
  pad('Ratio', 7, true) + ' | ' +
  pad('Err %', 8, true)
);
console.log('  ' + '-'.repeat(97));

const fpsAbsPctErrors = [];
let maxFpsErrPct = 0;
let maxFpsErrAnchor = '';

for (const rec of perfAnchors) {
  const out = evaluateConfig(rec.config, calibrationData);
  assertFinite(out.perf.e2e_latency_s, `${rec.id}.perf.e2e_latency_s`);
  assertFinite(out.perf.total_fps, `${rec.id}.perf.total_fps`);
  assertFinite(out.perf.per_gpu_fps, `${rec.id}.perf.per_gpu_fps`);
  assertFinite(out.perf.denoise_fps, `${rec.id}.perf.denoise_fps`);
  assertFinite(out.perf.vsec_per_gpu_hr, `${rec.id}.perf.vsec_per_gpu_hr`);

  const measLat = rec.metrics.e2e_latency_s;
  const measFps = rec.metrics.total_fps ?? (out.tokens.F_aligned / measLat);
  const predLat = out.perf.e2e_latency_s;
  const predFps = out.perf.total_fps;
  const ratio = predFps / measFps;
  const pct = ((predFps - measFps) / measFps) * 100;
  const absPct = Math.abs(pct);
  fpsAbsPctErrors.push(absPct);
  if (absPct > maxFpsErrPct) {
    maxFpsErrPct = absPct;
    maxFpsErrAnchor = rec.id;
  }

  console.log(
    '  ' +
    pad(rec.id, 38) + ' | ' +
    pad(`${measFps.toFixed(2)} (${measLat.toFixed(1)}s)`, 16, true) + ' | ' +
    pad(`${predFps.toFixed(2)} (${predLat.toFixed(1)}s)`, 16, true) + ' | ' +
    pad(ratio.toFixed(2) + 'x', 7, true) + ' | ' +
    pad((pct >= 0 ? '+' : '') + pct.toFixed(1) + '%', 8, true)
  );
}

const fpsMape = fpsAbsPctErrors.reduce((a, b) => a + b, 0) / fpsAbsPctErrors.length;
console.log('  ' + '-'.repeat(97));
console.log(`  Throughput MAPE: ${fpsMape.toFixed(2)}% across ${perfAnchors.length} anchors (max abs error: ${maxFpsErrPct.toFixed(2)}% on ${maxFpsErrAnchor})`);
assert.ok(fpsMape < 15.0, `Throughput MAPE (${fpsMape.toFixed(2)}%) exceeded 15% threshold!`);
console.log('  PASS  Throughput Roofline calibration verified.\n');

// -----------------------------------------------------------------------------
// 5. Compatibility & Hard Exclusion Rule Verification
// -----------------------------------------------------------------------------
console.log('[5/6] Compatibility & Hard Exclusion Rule Verification');
const baseValid = {
  gpu_id: 'b200_180g',
  engine: 'sglang',
  model_id: 'h3_base',
  precision: 'bf16',
  attention: 'dense',
  offload_mode: 'O0_resident',
  total_gpus: 4,
  dp: 1,
  tp: 1,
  ulysses: 4,
  ring: 1,
  allgather_kv: 1,
  cache_dit: false,
  fsdp_hsdp: false,
  interconnect: 'intra_nvlink',
};

const compatTests = [
  {
    name: 'Valid baseline 4xB200 SGLang U4 BF16',
    cfg: { ...baseValid },
    expectValid: true,
  },
  {
    name: 'B300 rejects subblock_75 on SGLang',
    cfg: { ...baseValid, gpu_id: 'b300_288g', attention: 'subblock_75' },
    expectValid: false,
    expectCode: 'B300_SUBBLOCK_UNSUPPORTED',
  },
  {
    name: 'B300 rejects convrot_int8',
    cfg: { ...baseValid, gpu_id: 'b300_288g', precision: 'convrot_int8' },
    expectValid: false,
    expectCode: 'B300_CONVROT_INT8_UNSUPPORTED',
  },
  {
    name: 'PRO 6000 rejects TRTLLM Skip-Softmax',
    cfg: { ...baseValid, gpu_id: 'pro6000_server_96g', attention: 'trtllm_skip_softmax' },
    expectValid: false,
    expectCode: 'TRTLLM_ATTN_UNSUPPORTED',
  },
  {
    name: 'PRO 6000 rejects SGLang video_sparse_attn_h3 (use vLLM FASTVIDEO_VSA)',
    cfg: { ...baseValid, gpu_id: 'pro6000_server_96g', engine: 'sglang', model_id: 'fasth3_v2_8s_vsa', attention: 'vsa_h3' },
    expectValid: false,
    expectCode: 'PRO6000_SGLANG_VSA_UNSUPPORTED',
  },
  {
    name: 'PRO 6000 accepts vLLM FASTVIDEO_VSA and warns on PCIe Gen5 (no NVLink)',
    cfg: { ...baseValid, gpu_id: 'pro6000_server_96g', engine: 'vllm_omni', model_id: 'fasth3_v2_8s_vsa', attention: 'vsa_h3' },
    expectValid: true,
    expectWarningCode: 'PRO6000_NO_NVLINK_PCIE_FALLBACK',
  },
  {
    name: 'Hopper H800 rejects NVFP4 QAD',
    cfg: { ...baseValid, gpu_id: 'h800_80g', precision: 'nvfp4_qad' },
    expectValid: false,
    expectCode: 'HOPPER_NVFP4_UNSUPPORTED',
  },
  {
    name: 'Hopper H20 rejects TRTLLM Skip-Softmax',
    cfg: { ...baseValid, gpu_id: 'h20_96g', attention: 'trtllm_sage_skip' },
    expectValid: false,
    expectCode: 'TRTLLM_ATTN_UNSUPPORTED',
  },
  {
    name: 'B200 rejects Spark-H3 (SM100 WIP)',
    cfg: { ...baseValid, gpu_id: 'b200_180g', engine: 'spark_h3_standalone', attention: 'spark_h3_20' },
    expectValid: false,
    expectCode: 'SPARK_H3_SM100_UNSUPPORTED',
  },
  {
    name: 'Ring SP > 1 rejects Sparse Attention (Sol-Attn)',
    cfg: { ...baseValid, total_gpus: 16, ulysses: 8, ring: 2, interconnect: 'rdma_400g_8rail', attention: 'sol_attn' },
    expectValid: false,
    expectCode: 'RING_OR_AGKV_SPARSE_UNSUPPORTED',
  },
  {
    name: 'vLLM-Omni VDN-H3 rejects Ulysses SP (TP only)',
    cfg: { ...baseValid, engine: 'vllm_omni', model_id: 'vdn_8s', attention: 'vdn_hybrid', tp: 1, ulysses: 4 },
    expectValid: false,
    expectCode: 'VLLM_VDN_TP_ONLY',
  },
  {
    name: 'vLLM-Omni VDN-H3 accepts TP=4 U=1',
    cfg: { ...baseValid, engine: 'vllm_omni', model_id: 'vdn_8s', attention: 'vdn_hybrid', tp: 4, ulysses: 1 },
    expectValid: true,
  },
  {
    name: 'Cache-DiT rejects FastH3',
    cfg: { ...baseValid, model_id: 'fasth3_v1_4s_dense', attention: 'dense', cache_dit: true },
    expectValid: false,
    expectCode: 'CACHE_DIT_FASTH3_UNSUPPORTED',
  },
  {
    name: 'Cache-DiT rejects VDN-H3',
    cfg: { ...baseValid, model_id: 'vdn_50s', attention: 'vdn_hybrid', cache_dit: true },
    expectValid: false,
    expectCode: 'CACHE_DIT_VDN_UNSUPPORTED',
  },
  {
    name: 'Cache-DiT rejects SGLang FSDP',
    cfg: { ...baseValid, fsdp_hsdp: true, cache_dit: true },
    expectValid: false,
    expectCode: 'CACHE_DIT_FSDP_UNSUPPORTED',
  },
  {
    name: 'SGLang TP x Ulysses divisibility rejects TP=4 x U=4 (16 does not divide 8)',
    cfg: { ...baseValid, total_gpus: 16, tp: 4, ulysses: 4, ring: 1 },
    expectValid: false,
    expectCode: 'SGLANG_TP_ULYSSES_DIVISIBILITY',
  },
  {
    name: 'Invalid TP=3 rejected',
    cfg: { ...baseValid, total_gpus: 3, tp: 3, ulysses: 1 },
    expectValid: false,
    expectCode: 'INVALID_TP_SIZE',
  },
  {
    name: 'CFG Parallel > 1 rejected (MiniMax H3 is CFG-distilled)',
    cfg: { ...baseValid, cfg_parallel: 2 },
    expectValid: false,
    expectCode: 'CFG_PARALLEL_UNSUPPORTED',
  },
  {
    name: 'H800 80G 1-GPU BF16 resident rejected (guaranteed OOM)',
    cfg: { ...baseValid, gpu_id: 'h800_80g', total_gpus: 1, ulysses: 1, offload_mode: 'O0_resident' },
    expectValid: false,
    expectCode: 'H800_1GPU_BF16_RESIDENT_OOM',
  },
  {
    name: 'vLLM Step-Execution rejects SGLang & Cache-DiT',
    cfg: { ...baseValid, engine: 'vllm_omni', concurrency: 4, concurrency_mode: 'vllm_step_cobatch', cache_dit: true },
    expectValid: false,
    expectCode: 'CACHE_DIT_STEP_EXEC_UNSUPPORTED',
  },
  {
    name: 'pi-H3 2s rejected on vLLM-Omni (SGLang only)',
    cfg: { ...baseValid, engine: 'vllm_omni', model_id: 'pi_h3_2s' },
    expectValid: false,
    expectCode: 'MODEL_ENGINE_UNSUPPORTED',
  },
];

for (const ct of compatTests) {
  const v = validateConfig(ct.cfg);
  assert.equal(v.valid, ct.expectValid, `${ct.name}: expected valid=${ct.expectValid}, got ${v.valid} (errors: ${JSON.stringify(v.errors)})`);
  if (ct.expectCode) {
    const codes = v.errors.map((e) => e.code);
    assert.ok(codes.includes(ct.expectCode), `${ct.name}: expected error code ${ct.expectCode}, got [${codes.join(', ')}]`);
  }
  if (ct.expectWarningCode) {
    const wCodes = v.warnings.map((w) => w.code);
    assert.ok(wCodes.includes(ct.expectWarningCode), `${ct.name}: expected warning code ${ct.expectWarningCode}, got [${wCodes.join(', ')}]`);
  }
  console.log(`  PASS  ${ct.name}`);
}
console.log();

// -----------------------------------------------------------------------------
// 6. All 4 Curve Generators & CLI Command Generation Verification
// -----------------------------------------------------------------------------
console.log('[6/6] Curve Generators & CLI Command Verification');

// Verify all required catalogs exist and have expected keys
assert.deepEqual(
  Object.keys(GPUS).sort(),
  ['b200_180g', 'b300_288g', 'gb200_185g', 'h20_3e_141g', 'h20_96g', 'h800_80g', 'pro6000_server_96g', 'pro6000_ws_96g'].sort(),
  'GPUS catalog keys mismatch'
);
assert.deepEqual(
  Object.keys(INTERCONNECTS).sort(),
  ['intra_nvlink', 'rdma_400g_8rail', 'rdma_400g_shared'].sort(),
  'INTERCONNECTS catalog keys mismatch'
);
assert.equal(Object.keys(MODELS).length, 13, 'Expected 13 models in MODELS');
assert.equal(Object.keys(ATTENTION_BACKENDS).length, 11, 'Expected 11 attention backends');
assert.equal(Object.keys(PRECISION_MODES).length, 4, 'Expected 4 precision modes');
assert.equal(Object.keys(OFFLOAD_MODES).length, 4, 'Expected 4 offload modes');

for (const mode of ['dp_replicas', 'vllm_step_cobatch', 'fifo_queue']) {
  const curveCfg = {
    gpu_id: 'h800_80g',
    engine: mode === 'vllm_step_cobatch' ? 'vllm_omni' : 'sglang',
    model_id: 'h3_base',
    precision: 'bf16',
    attention: 'dense',
    offload_mode: 'O0_resident',
    adaln_online: true,
    encoder_fold: true,
    total_gpus: 8,
    dp: 1,
    tp: 2,
    ulysses: 4,
    ring: 1,
    allgather_kv: 1,
    width: 1344,
    height: 768,
    duration_sec: 5.0,
    concurrency: 1,
    concurrency_mode: mode,
  };
  const curves = generateCurves(curveCfg, calibrationData, { includeSingleGpuAnchor: true });
  assert.equal(curves.vram_vs_concurrency.length, 7, `${mode}: concurrency curve must have 7 points`);
  assert.equal(curves.fps_vs_concurrency.length, 7, `${mode}: fps concurrency curve must have 7 points`);
  assert.equal(curves.vram_vs_duration.length, 10, `${mode}: duration curve must have 10 points`);
  assert.equal(curves.fps_vs_duration.length, 10, `${mode}: fps duration curve must have 10 points`);
  assert.equal(curves.vram_vs_resolution.length, 5, `${mode}: resolution curve must have 5 points`);
  assert.equal(curves.fps_vs_resolution.length, 5, `${mode}: fps resolution curve must have 5 points`);
  assert.equal(curves.vram_vs_gpus.length, 5, `${mode}: gpus curve with 1x anchor must have 5 points`);
  assert.equal(curves.fps_vs_gpus.length, 5, `${mode}: fps gpus curve with 1x anchor must have 5 points`);

  // Verify 16-GPU cross-node RDMA transition marker
  const p16 = curves.vram_vs_gpus.find((p) => p.total_gpus === 16);
  assert.ok(p16 && p16.cross_node_rdma === true && p16.transition_marker, `${mode}: 16-GPU RDMA marker missing`);

  for (const [seriesName, pts] of Object.entries(curves)) {
    for (const pt of pts) {
      assertFinite(pt.y, `${mode}.${seriesName}.y`);
      if (pt.vram_gib !== undefined) assertFinite(pt.vram_gib, `${mode}.${seriesName}.vram_gib`);
      if (pt.total_fps !== undefined) assertFinite(pt.total_fps, `${mode}.${seriesName}.total_fps`);
      if (pt.per_gpu_fps !== undefined) assertFinite(pt.per_gpu_fps, `${mode}.${seriesName}.per_gpu_fps`);
      if (pt.e2e_latency_s !== undefined) assertFinite(pt.e2e_latency_s, `${mode}.${seriesName}.e2e_latency_s`);
    }
  }
  console.log(`  PASS  generateCurves(${mode}) — all 8 series valid, finite, 8->16 RDMA marker present`);
}

// Verify default GPU curve without single-GPU anchor has [2, 4, 8, 16]
const defaultCurves = generateCurves({ gpu_id: 'b200_180g', total_gpus: 4, ulysses: 4 }, calibrationData);
assert.deepEqual(defaultCurves.vram_vs_gpus.map((p) => p.total_gpus), [2, 4, 8, 16], 'Default GPU curve should be [2, 4, 8, 16]');
console.log('  PASS  Default GPU curve x-axis = [2, 4, 8, 16]');

// Verify CLI commands for SGLang & vLLM-Omni & pi-H3 DWD (skips Video VAE)
const sglEval = evaluateConfig({ gpu_id: 'b300_288g', engine: 'sglang', model_id: 'h3_base', precision: 'fp8', attention: 'trtllm_skip_softmax', total_gpus: 8, ulysses: 8 }, calibrationData);
assert.ok(sglEval.cli_command.includes('sglang serve') && sglEval.cli_command.includes('--quantization mxfp8') && sglEval.cli_command.includes('trtllm_skip_softmax'), 'SGLang CLI check');
const vllmEval = evaluateConfig({ gpu_id: 'pro6000_server_96g', engine: 'vllm_omni', model_id: 'fasth3_v2_8s_vsa', attention: 'vsa_h3', total_gpus: 4, tp: 2, ulysses: 2 }, calibrationData);
assert.ok(vllmEval.cli_command.includes('vllm serve') && vllmEval.cli_command.includes('FASTVIDEO_VSA') && vllmEval.cli_command.includes('--tensor-parallel-size 2'), 'vLLM CLI check');
const piEval = evaluateConfig({ gpu_id: 'b200_180g', engine: 'sglang', model_id: 'pi_h3_2s', total_gpus: 1, ulysses: 1 }, calibrationData);
assert.ok(piEval.vram.breakdown.vae_weights < 1.0 && piEval.perf.stage_s.vae_decode < 1.0, 'pi-H3 should skip Video VAE');
console.log('  PASS  CLI command generation (SGLang, vLLM-Omni) & pi-H3 DWD Video VAE skip verified.\n');

console.log('================================================================================');
console.log(`ALL CHECKS PASSED! (VRAM MAPE: ${vramMape.toFixed(2)}%, Throughput MAPE: ${fpsMape.toFixed(2)}%)`);
console.log('================================================================================');
