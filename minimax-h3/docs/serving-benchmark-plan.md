# MiniMax H3 多卡推理性能调研、显存计算器与实测校正计划

> 文档版本：v1.0 · 更新日期：2026-12-24  
> 调研依据：`sgl-project/sglang@17fe2dbf`（`v1.0.1`）、`vllm-project/vllm-omni@38e2c1ca`（`v0.34.0` / `v0.35.0rc1`）、`MiniMax-AI/MiniMax-H3@199b7d0e`、`SemiAnalysisAI/InferenceX@f6c3a7a6`、各 SOTA 优化项目截至 2026-12-24 的上游 `main` 源码，以及 NVIDIA 官方规格白皮书。

---

## 一、总体路线图与 Subagent 分工

整个研究拆分为 **第 0 步（Baseline 确认与 Submodule 接入）→ 第 1 步（OpenAI 风格 HTML 显存与性能计算器）→ 第 2 步（多卡 `frame/s` 排列组合实测与模型校正）** 三个阶段：

```text
[第 0 步] 确认 Baseline & 排列组合矩阵 ──► 接入 git submodules + 固定权重清单/评测契约
                    │
                    ▼
[第 1 步] OpenAI 风格 HTML 计算器 ──────► 5 款硬件 × 2 类互联 × 算法/并行/Offload 选择 + 显存/估算曲线
                    │                      （预留 calibration_data.json 实测叠加接口）
                    ▼
[第 2 步] 多卡实测（H800/H20/Pro6000/B200/B300）──► 补测 frame/s 与 NVML 显存曲线 ──► 回填校正计算器与报告
```

### 建议的并行 Subagent 拆分方式

| 阶段 | Subagent | 职责与交付物 | 可否并行 |
| --- | --- | --- | --- |
| **第 0 步** | `SA-0A` 引擎 Submodule 接入 | 添加并锁版核心推理框架与评测套件 `git submodule`（`third_party/`），记录 commit SHA 与环境依赖差异 | 与 `SA-0B` 并行 |
| **第 0 步** | `SA-0B` 权重清单与配置生成 | 编写 `minimax-h3/configs/baselines.yaml`、`checkpoints.yaml` 与兼容性校验脚本（拦截非法硬件/后端/并行组合） | 与 `SA-0A` 并行 |
| **第 1 步** | `SA-1A` 物理建模与锚点校验 | 实现精确 H3 Token / FLOPs / 显存 / 通信解析模型（含 15+ 条公开实测 VRAM 锚点误差回归测试） | 先行输出 JS 模型模块 |
| **第 1 步** | `SA-1B` OpenAI 风格 UI 与曲线 | 构建 `minimax-h3/calculator/index.html`（OpenAI 极简视觉、多配置对比、3 类核心显存曲线 + 堆叠拆解 + 估算 `frame/s`） | 依赖 `SA-1A` 接口契约 |
| **第 2 步** | `SA-2A` 统一压测 Harness | 基于 `InferenceX/video-generation/specs/h3-v2.yaml` 封装统一启动/采集脚本（同时抓 `frame/s`、E2E/Denoise/VAE 分段耗时、NVML 峰值显存、功耗与样片） | 与硬件就绪并行 |
| **第 2 步** | `SA-2B..E` 按硬件分片执行 | 每类可用硬件独立一个 Subagent（如 `H800`、`H20`、`Pro6000`、`B200/B300`），按 P0→P1→P2 跑完各自有效组合并落盘 `results/<gpu>/*.json` | 多卡并行 |
| **第 2 步** | `SA-2F` 回归校正与双轨画质评估 | 汇总实测 `frame/s` 与峰值显存，拟合 allocator/通信校正系数回填至 HTML 计算器 `calibration_data.json`，并输出画质对照报告 | 依赖 `SA-2B..E` |

---

## 二、先对齐的核心前提与踩坑预警（源码实证）

在确定 Baseline 之前，有 **6 条必须先对齐的源码事实**，直接决定配置合法性与计算器公式：

1. **`sgl-project/sglang-omni` 不支持 MiniMax H3**：核查截至 `2026-12-24` 的 `sglang-omni@900b9041`，该仓库仅支持 `MiniMax-Music3` 与语音/实时对话链路，**无任何 MiniMax H3 代码**。SGLang 体系下全部 H3 服务化、稀疏注意力与蒸馏管线均在 **`sgl-project/sglang`（SGLang Diffusion / `python/sglang/multimodal_gen/`）**。
2. **MiniMax H3 没有 CFG=2 负分支**：官方开源版 `FL2VA` 与 `Ref2VA` 均已做 CFG 蒸馏（`guidance_scale=1.0`，单步仅 1 次 DiT 前向）。因此 **CFG Parallel 不适用**（`vLLM-Omni` 对 `--cfg-parallel-size > 1` 直接报错，`SGLang` 会空转浪费卡数）。
3. **精确视频/音频 Token 公式（避免 15.6% 估算偏差）**：
   - 视频帧数（固定 24 fps）按 `17n + 5` 向上对齐，潜空间帧数按 **`5n + 2`** 计算（有效时间压缩率 `3.4×`，**不是**标准 `4×`）：
     $$
     F_{\text{aligned}} = 17n + 5,\quad n = \left\lceil \frac{\max(\mathrm{round}(24 T_{\text{sec}}) - 5,\, 0)}{17} \right\rceil,\quad F_{\text{lat}} = 5n + 2
     $$
   - 视频 token：$N_{\text{vid}} = F_{\text{lat}} \cdot (H/32) \cdot (W/32)$；立体声音频 token（32 kHz、每声道 40 tok/s、双声道 channel-major 拼接）：$N_{\text{aud}} = 2 \cdot \mathrm{round}(F_{\text{aligned}}/24 \times 40) \approx 80 T_{\text{sec}}$。
   - 768p（`1344×768`）典型序列长度：**5s (`124f`) ≈ 38.0K**、**10s (`243f`) ≈ 73.6K**、**15s (`362f`) ≈ 109.3K**；2K 5s (`2560×1440`) ≈ **133.9K**。
4. **并行整除硬约束**：H3 DiT 有 `56` 个注意力头（$56 = 8 \times 7$）、音频 patch 输出维度 `32`、packed sequence 对齐 `64`。
   - **SGLang Diffusion**：`tp_size ∈ {1, 2, 4, 8}`，且 **`tp_size × ulysses_degree` 必须整除 `8`**；`ring_degree` 仅用于跨机且仅支持 Dense `fa`/`aiter`（**所有稀疏后端均拒绝 Ring SP**）；不支持 `PP`。
   - **vLLM-Omni**：`TP ∈ {1, 2, 4, 8}`（2 的幂次），`(56 / TP) % USP == 0`；支持 **HSDP / Partial HSDP**（可叠 Ulysses，互斥 TP/DP）和 **AllGather-KV SP**（仅 Dense）；**`VDNH3_ATTN` 仅支持 TP（拒绝 Ulysses）**；跨机 H3 目前在官方文档中标注为尚未验证。
5. **并发请求的本质区别（决定显存 vs 并发曲线形态）**：
   - **SGLang Diffusion**：H3（`TI2V`）当前**不支持跨请求动态合批（DiT 恒为 `batch=1`）**，单副本多并发走 FIFO 排队；横向扩展靠 **`--dp-size` 多副本**。
   - **vLLM-Omni**：默认 `--max-num-seqs 1` 也是 FIFO 排队；开启 `--step-execution --max-num-seqs C` 支持步级打包合批（仅限 `FLASH_ATTN`，且互斥 Cache-DiT / DLO），但激活显存随 `C` 线性增长，且 2×H100 实测 `C=4` 反降吞吐（-4%）并抬高平均延迟（+57%）。
6. **五款目标硬件的关键架构限制**：
   - **RTX PRO 6000 Blackwell（`sm_120`，96 GB GDDR7）**：**无 NVLink**，仅 PCIe Gen5 x16（64 GB/s 单向，跨 CPU Root Complex 降至 25–35 GB/s）；不支持 `TRTLLM_ATTN`、`FA4 SubBlock` 与 SGLang `video_sparse_attn_h3`（可用 `CUDNN_ATTN`、`fp8_fa_sm120`、`subblock_sparse_attn`、`sol_attn` 或 vLLM FlashInfer/cuDNN VSA）。
   - **B300 SXM（`sm_103`，288 GB dec / 268.6 GiB usable）**：BF16/FP8 算力与 B200 相同，**FP4 稠密算力 1.5×（13.5 PFLOPS）且 Softmax `EX2` 翻倍**，但 **INT8 Tensor Core 极低（0.15 POPS）**；SGLang 明确拒绝在 `sm_103` 上运行 `subblock_sparse_attn` 与 `convrot_int8`。
   - **H20 有两档显存 SKU**：**H20 96 GB（95.6 GiB，4.0 TB/s）** 与 **H20-3e 141 GB（140.4 GiB，4.8 TB/s）**，两者算力完全相同（148 BF16 / 296 FP8 TFLOPS，NVLink 900 GB/s 双向），但 96 GB 版在 4×U4 BF16 常驻下峰值 `94.5–96.1 GiB` 处于 OOM 边缘，必须区分建模与测试。

---

## 三、第 0 步：待确认的 Baseline 与 Submodule 接入方案

### 3.1 建议接入的 Git Submodule 清单（`third_party/`）

将「**可运行代码仓库（适合做 git submodule）**」与「**纯权重 HuggingFace Checkpoint（用版本锁定清单管理，不做 submodule）**」清晰分开：

#### A. 核心必选 Submodules（官方 Baseline + 统一评测契约，共 4 个）

| 序号 | 本地路径 | 上游仓库 | 当前最新 `main`（2026-12-24） | 角色定位 |
| --- | --- | --- | --- | --- |
| **M1** | `third_party/sglang` | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) | `17fe2dbfcb`（Release `v1.0.1`） | **官方 Baseline 1（SGLang Diffusion）**：内置 SubBlock、Sol-Attn、Cube Sparse、TRTLLM Skip-Softmax、VSA-H3、VDN Hybrid、Cache-DiT、Online AdaLN、FP8/MXFP8/ConvRot-INT8 |
| **M2** | `third_party/vllm-omni` | [`vllm-project/vllm-omni`](https://github.com/vllm-project/vllm-omni) | `38e2c1ca67`（`v0.34.0` / `v0.35.0rc1`） | **官方 Baseline 2（vLLM-Omni）**：内置 TRTLLM Skip-Softmax+SAGE、FA4 SubBlock POC、FASTVIDEO_VSA、VDNH3_ATTN、HSDP/Partial-HSDP、DLO/Submodule Offload、Cache-DiT/TeaCache、Step-Execution |
| **M3** | `third_party/InferenceX` | [`SemiAnalysisAI/InferenceX`](https://github.com/SemiAnalysisAI/InferenceX) | `f6c3a7a6ae` | **标准评测契约与 Prompt 集**：复用 `video-generation/specs/h3-v2.yaml`（20 条 `release-v2` prompt + 1 条独立 warmup、统一种子与 ffmpeg 编码参数），确保跨卡/跨框架绝对可比 |
| **M4** | `third_party/MiniMax-H3` | [`MiniMax-AI/MiniMax-H3`](https://github.com/MiniMax-AI/MiniMax-H3) | `199b7d0e1f` | **官方原版模型配置与参考契约**（`FL2VA`/`Ref2VA` config、prompt 规范、基线元数据） |

#### B. 推荐接入的 SOTA 魔改/独立优化 Submodules（按需勾选，建议至少选 O1–O4）

| 序号 | 本地路径 | 上游仓库 | 最新提交 | 为什么需要单独接入（SGLang / vLLM-Omni 覆盖不到什么？） |
| --- | --- | --- | --- | --- |
| **O1** | `third_party/FastVideo` | [`hao-ai-lab/FastVideo`](https://github.com/hao-ai-lab/FastVideo) | `86b981518b` | FastH3 全家桶（V1/V2/Omni/Trim/QAD-v2）及 `fastvideo-kernel`（SM100 `tcgen05` / Triton VSA 源码）；权重可直接加载进 SGLang/vLLM-Omni，接入源码便于 profiler 对照与 kernel 调优 |
| **O2** | `third_party/vdn-minimax-h3` | [`OpenVDN/vdn-minimax-h3`](https://github.com/OpenVDN/vdn-minimax-h3) | `e262cb5770` | VDN-H3 50 步纯混合注意力（`stage-b-step-2000`）与 8 步 DMD（`stage-dmd-step-250`）官方参考实现（含 5+3 branch-parallel 对照）；SGLang/vLLM-Omni 已原生支持其权重 |
| **O3** | `third_party/Spark-H3` | [`zechengtang/Spark-H3`](https://github.com/zechengtang/Spark-H3) | `f82207533c` | **当前画质最强 Training-Free 稀疏注意力**（14.4s 20% 密度比 Sol-Attn 高 **+5.5 dB PSNR**），**尚未合入 SGLang / vLLM-Omni**；提供独立 Diffusers/CUDA 包（注意：SM100 内核仍在开发中，先测 SM90/SM120） |
| **O4** | `third_party/Sana-sol-engine` | [`NVlabs/Sana`](https://github.com/NVlabs/Sana/tree/sol-engine) (`-b sol-engine`) | `b4f2361412` | 提供 SGLang `sol_attn` 依赖的 NVIDIA `sol-attn` 内核源码，以及 NVIDIA 全栈魔改基线 **Sol-Engine**（可作为单卡/多卡极速上限对照） |
| **O5** *(可选)* | `third_party/LightX2V` | [`ModelTC/LightX2V`](https://github.com/ModelTC/LightX2V) | `986a70b09a` | 仅当需要实测 **LightX2V Turbo-SLA（4 步 + 85% SLA 稀疏）** 时必须接入（SGLang/vLLM-Omni 明确不支持 SLA 适配器；纯 `LightX2V Turbo` 稠密 LoRA 已可直接在两套官方引擎加载） |
| **O6** *(可选)* | `third_party/Miowtion` | [`veda-sparse/Miowtion`](https://github.com/veda-sparse/Miowtion) | `ffbb4c29d9` | **Veda-Sparse**（步数无关外部 Tile Predictor + FA4 CuTe/Triton 稀疏核），尚未合入 SGLang/vLLM-Omni，可与任意步数/LoRA 正交组合 |

> **未开源说明**：论文 **[StripeAttn](https://arxiv.org/abs/2612.12344)**（4×H100 1.77× E2E，Zero-copy Paged FA3）与 **[CubeSA](https://arxiv.org/abs/2612.25814)**（共享 Token 级 Top-P）截至 2026-12-24 **均无公开 GitHub 仓库**，暂只作为论文参考锚点；若后续立项自研，将在 `minimax-h3/kernels/` 下复现。

### 3.2 统一管理的 HuggingFace 权重清单（写入 `minimax-h3/configs/checkpoints.yaml`）

为了严格拆解「**少跑几步（蒸馏）**」与「**每步少算（稀疏注意力）**」的各自贡献，权重按 **4 个对照组** 分层锁定：

| 组别 | 代号 | HuggingFace Checkpoint ID | 步数 / 稀疏类型 | 支持模态 | 运行引擎 |
| --- | --- | --- | --- | --- | --- |
| **官方原版** | `H3-Base` | `MiniMaxAI/MiniMax-H3` (pin `42ed227ee7df`) | 49 NFE · Full Attn | T2VA / FL2VA / Ref2VA | SGLang, vLLM-Omni |
| **纯少步蒸馏对照** *(稠密注意力)* | `FastH3-4s-Dense` | `FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree` | 4 NFE · Dense | T2VA | SGLang, vLLM-Omni |
| **纯少步蒸馏对照** | `LightX2V-Turbo` | `lightx2v/Minimax-h3-Turbo` (4/8-step LoRA) | 4 / 8 NFE · Dense | T2VA / FL2VA / Ref2VA | SGLang, vLLM-Omni |
| **纯少步蒸馏对照** | `PAI-PDD-8s` | `alibaba-pai/MiniMax-H3-Acc-LoRAs` | 8 NFE · Dense (PDD) | T2VA / FL2VA / Ref2VA | SGLang, vLLM-Omni |
| **纯少步蒸馏对照** | `pi-H3` | `Lakonik/pi-H3` (`2step` / `4step`, +DWD pixel head) | 2 / 4 NFE · Dense | T2VA / FL2VA | SGLang |
| **纯少步蒸馏对照** | `Pika-Flex-6s` | `Pika-Labs/Pika-H3-Flex` | 6 NFE · Dense | T2VA / FL2VA / Ref2VA | SGLang, vLLM-Omni |
| **纯后训练稀疏对照** *(不减步数)* | `VDN-50s` | `OpenVDN/vdn-minimax-h3` (`stage-b-step-2000`) | 49/50 NFE · Hybrid Window+DeltaNet | T2VA / FL2VA | SGLang, vLLM-Omni, OpenVDN |
| **纯后训练稀疏对照** *(可选)* | `Veda-Sparse` | `Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview` | 任意 NFE · 90% Tile Sparse | T2VA / FL2VA (另有 R2VA 版) | Miowtion |
| **蒸馏 + 稀疏联合** | `FastH3-4s-VSA` | `FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` | 4 NFE · 90% VSA-64 | T2VA | SGLang, vLLM-Omni, FastVideo |
| **蒸馏 + 稀疏联合** | `FastH3-8s-V2` | `FastVideo/FastVideo-FastH3-8-Step-V2` (+ `FastH3-QAD-v2` NVFP4) | 8 NFE · 80% VSA-64 | T2VA | SGLang, vLLM-Omni, FastVideo |
| **蒸馏 + 稀疏联合** | `FastH3-Omni-8s` | `FastVideo/FastVideo-FastH3-Omni-8-Step-V1` (+ `NVFP4-QAD` + `NVFP4-VAE`) | 8 NFE · 90% VSA-128 | **Ref2VA** | SGLang, vLLM-Omni, FastVideo |
| **蒸馏 + 稀疏联合** | `VDN-8s` | `OpenVDN/vdn-minimax-h3` (`stage-dmd-step-250`) | 8 NFE · Hybrid Window+DeltaNet | T2VA / FL2VA | SGLang (Ulysses+MXFP8), vLLM-Omni (TP) |
| **蒸馏 + 稀疏联合** *(可选)* | `Turbo-SLA-4s` | `lightx2v/Minimax-h3-Turbo-SLA` | 4 NFE · 85% SLA | T2VA / FL2VA | LightX2V |

---

## 四、排列组合实验配置矩阵（完整变量轴 + 剪枝后的可执行矩阵）

若对所有变量做无剪枝笛卡尔积会超过数万组。这里先完整列出 **7 条配置轴与硬排除规则**，再给出 **4 条分层实验轨（P0 必测 / P1 扩展 / P2 深挖）**。

### 4.1 完整 7 维配置轴

| 维度 | 取值空间 | 核心 CLI 参数对照（SGLang / vLLM-Omni） |
| --- | --- | --- |
| **A. 硬件** | `H800 (80G)` · `H20 (96G)` · `H20-3e (141G)` · `RTX PRO 6000 Blackwell (96G, PCIe)` · `B200 (180G)` · `B300 (288G)` | — |
| **B. 互联与卡数** | 单机偶数卡 `2, 4, 8`（+ 可常驻时的 `1` 卡锚点）× `NVLink`（Pro6000 为 `PCIe Gen5`）；跨机 `16` 卡（2×8）× `400Gbps RDMA`（8-rail vs 共享 NIC） | SGLang: `--num-gpus N --nnodes M --dist-init-addr ...`<br>vLLM: `deploy YAML` / `ray` |
| **C. 并行策略** | • `Pure Ulysses`: `TP1 × U{2,4,8}`<br>• `Hybrid TP+SP`: `TP2 × U{1,2,4}`, `TP4 × U{1,2}`<br>• `Pure TP`: `TP{2,4,8} × U1`<br>• `Sharded+SP`: `FSDP+U{4,8}` (SGLang) / `HSDP+U{4,8}` & `Partial-HSDP` (vLLM)<br>• `Cross-Node SP`: `U8 × Ring2` (SGLang) / `U8 × AG-KV2` (vLLM, Dense only)<br>• `Replica DP`: `DP{2,4} × (TP/U)` | SGLang: `--tp-size`, `--ulysses-degree`, `--ring-degree`, `--use-fsdp-inference`, `--dp-size`, `--encoder-parallel {auto,replicate}`<br>vLLM: `--tensor-parallel-size`, `--usp`, `--ring`, `--allgather-degree`, `--use-hsdp`, `--hsdp-shard-layers`, `--text-encoder-tp-size`, `--vae-patch-parallel-size`, YAML `num_replicas` |
| **D. 精度 / 量化** | `BF16` · `Online FP8 / MXFP8` · `ConvRot INT8`（非 B300）· `NVFP4 QAD`（Blackwell `sm_100/103/120`） | SGLang: `--quantization {fp8,mxfp8,convrot_int8}`<br>vLLM: `--quantization {fp8,int8,convrot_int8}` / pre-quantized NVFP4 |
| **E. 显存与 Offload** | • `O0 Resident`（全常驻，启用无损 AdaLN + Encoder Fold/TP）<br>• `O1 AdaLN+TE-Offload`（仅 Text Encoder 层级卸载 + 无损 AdaLN）<br>• `O2 Layerwise/DLO (r=20 / r=35)`（部分 DiT 层常驻，流式预取）<br>• `O3 Layerwise/DLO (r=0)`（极低显存全层流式）<br>• `O4 Module CPU Offload`（整模块换出对照） | SGLang: `--minimax-h3-adaln-online`, `--encoder-parallel auto`, `--layerwise-offload-components dit,text_encoder`, `--dit-layerwise-resident-layers R`, `--dit-cpu-offload`<br>vLLM: `--diffusion-offload-config '{"mode":"layer",...}'`, `--enable-distributed-layerwise-offload --dlo-resident-layers R`, `--enable-submodule-offload`, `--enable-cpu-offload` |
| **F. 注意力与缓存** | **Dense**: `FA3/FA4` / `cuDNN SDPA` / `TRTLLM_ATTN`<br>**Training-Free Sparse**: `SubBlock (0.75/0.80)` · `Sol-Attn (tau=1.0 / Sage→Sol)` · `TRTLLM Skip-Softmax (+SAGE FP8)` · `Cube Sparse` · `Spark-H3 (10%/20%)`<br>**Post-Train Sparse**: `VSA-H3 (80%/90%)` · `VDN Hybrid` · `SLA (85%)` · `Veda (90%)`<br>**Step Cache**: `Off` vs `Cache-DiT (conservative)` vs `TeaCache (vLLM FL2VA)` | SGLang: `--attention-backend`, `--component-attention-backends`, `--attention-backend-config`, `--enable-cache-dit`, `skip_softmax_params`<br>vLLM: `--diffusion-attention-backend`, `--diffusion-attention-config`, `--cache-backend {cache_dit,tea_cache}` |
| **G. 负载与并发** | **视频规格**：`480p 5s (864×480, 124f)` · **`768p 5s (1344×768, 124f 主测)`** · `768p 10s (243f)` · `768p 15s (362f)` · `1080p 5s (1920×1088, 124f)` · `2K 5s (2560×1440, 124f)`<br>**并发数**：`C ∈ {1, 2, 4, 8}`（区分 `FIFO Queue` / `vLLM Step-Exec Co-Batch` / `DP Multi-Replica`） | 统一遵循 `InferenceX h3-v2.yaml`（`release-v2` prompt 集、禁用跨请求 conditioning cache、24 fps、32 kHz stereo） |

### 4.2 自动剪枝的硬互斥规则（供第 0 步校验脚本与第 1 步计算器共用）

1. `B300 (sm_103)` ❌ SGLang `subblock_sparse_attn`、❌ `convrot_int8`。
2. `Pro6000 (sm_120)` ❌ `TRTLLM_ATTN` / `Skip-Softmax`、❌ `FA4 SubBlock`、❌ SGLang `video_sparse_attn_h3`（走 vLLM FlashInfer/cuDNN VSA）、❌ NVLink。
3. `H800 / H20 (sm_90)` ❌ 原生 `NVFP4` Tensor Core、❌ `TRTLLM_ATTN`。
4. `Ring SP > 1` 或 `AllGather-KV > 1` ❌ 所有稀疏注意力后端（仅 Dense）。
5. `vLLM-Omni + VDN-H3` ❌ Ulysses SP / Ring SP（仅支持 TP）。
6. `Cache-DiT / quality="high"` ❌ `FastH3`、❌ `VDN-H3`、❌ `--use-fsdp-inference`、❌ vLLM `--step-execution`。
7. `80G H800` 单卡 BF16 全常驻 ❌（必然 OOM，必须叠 `TP≥2` / `FSDP` / `FP8+AdaLN` / `Offload`）。

### 4.3 分层可执行排列组合矩阵（第 2 步实测清单）

| 轨道 | 优先级 | 测试目标 | 排列组合范围（已剪枝） |
| --- | :---: | --- | --- |
| **Track 0：官方 Dense Baseline 基准线** | **P0** | 确立各卡 × 引擎 × 并行拓扑的 `frame/s`、延迟与显存锚点 | `{SGLang, vLLM-Omni}` × `H3-Base (49 NFE, BF16)` × 偶数卡 `{2, 4, 8}`（+可常驻时的 `1` 卡与跨机 `16` 卡 RDMA）× 典型并行 `{Pure Ulysses, TP2+Ulysses, FSDP/HSDP+Ulysses, U8×Ring2}`，主测 `768p 5s`，复核 `768p 10s/15s` |
| **Track 1：显存、Offload 与量化矩阵** | **P0** | 回答「80G/96G 卡怎么装得下、开 offload/量化慢多少、省多少显存」 | 在代表卡（`H800 80G`, `H20 96G`, `Pro6000 96G`, `B200/B300`）上交叉：`{BF16, FP8/MXFP8, ConvRot-INT8(非B300)}` × `{O0 Resident+AdaLN+EncFold, O1 TE-Offload, O2 DLO/Layerwise r=20/35, O3 Layerwise r=0, O4 Module CPU Offload}` |
| **Track 2：Training-Free 稀疏 × 缓存正交矩阵** | **P0** | 保留官方原版权重（49 NFE），测纯注意力和叠加缓存的真实加速与画质 | `{Dense, SubBlock(0.75), Sol-Attn(tau=1.0), Sage→Sol, TRTLLM Skip-Softmax(+SAGE FP8 on B200/B300), Cube Sparse}` × `{Cache Off, Cache-DiT conservative}` × `{768p 5s, 10s, 15s}`；另加 `Spark-H3 (10%/20%)` 独立对照（SM90/SM120） |
| **Track 3：少步蒸馏 × 后训练稀疏 2×2 解耦矩阵** | **P0/P1** | 彻底拆清「少步蒸馏」vs「后训练稀疏」各自收益与精度边界 | • **纯蒸馏**：`FastH3-4s-Dense`, `LightX2V-Turbo (4/8s)`, `PAI-PDD-8s`, `pi-H3 (2/4s)`, `Pika-Flex-6s`<br>• **纯后训练稀疏**：`VDN-50s`<br>• **联合方案**：`FastH3-4s-VSA`, `FastH3-8s-V2 (+NVFP4 QAD)`, `FastH3-Omni-8s (Ref2VA)`, `VDN-8s (BF16 & MXFP8)`；可选加测 `LightX2V Turbo-SLA`、`Veda-Sparse` |
| **Track 4：三类扫描曲线专项** | **P0** | 为第 1 步计算器提供全曲线校正点 | 在每类硬件上精选 3–4 条代表配置（Dense Baseline、最优 Training-Free、最优 Distill+Sparse、Offload 保底）扫描：<br>1. **并发扫描** `C = 1, 2, 4, 8`（FIFO 排队 vs `DP` 多副本 vs vLLM `step-execution` 合批）<br>2. **视频规格扫描** `480p 5s / 768p 5s / 768p 10s / 768p 15s / 1080p 5s / 2K 5s`<br>3. **卡数与互联扫描** `2, 4, 8`（NVLink / PCIe）及 `16`（400Gbps RDMA） |

---

## 五、第 1 步：OpenAI 风格 HTML 交互式计算器详细设计

**交付路径**：`minimax-h3/calculator/index.html`（单文件自包含，可离线双击打开，也可直接挂 GitHub Pages；预留 `minimax-h3/calculator/calibration_data.json` 供第 2 步实测叠加）。

### 5.1 视觉与交互风格（OpenAI Style）

- **色彩与排版**：浅色默认（`#FFFFFF` 画布、`#F7F7F8` 控件卡片、`#E5E7EB` 1px 细边框、`#0D0D0D` 主文字、`#6E6E80` 次文字、`#10A37F` 主强调色，配合克制的灰/蓝/琥珀多系列曲线；同步支持深色模式切换）。无渐变霓虹、无冗余阴影，数字全量 `font-variant-numeric: tabular-nums`。
- **布局结构**：
  - 顶部精简标题栏 + **配置快照对比栏（支持 Pin 最多 4 组配置同图叠加对比）** + `Export JSON / CSV` 按钮。
  - 左侧控制面板（硬件 / 互联 / 算法与权重 / 并行与显存策略 / 工作负载），实时检测非法组合并给出原因提示与一键修复建议。
  - 右侧主画布：顶部 4 张 KPI 摘要卡（**单卡峰值显存 & 余量/OOM 状态**、**宿主机 RAM 需求**、**估算 `frame/s`（总 / 单卡）**、**瓶颈诊断（Compute / Memory-BW / Comm / Host-PCIe）**）+ **堆叠显存构成条** + **4 组可切换/平铺交互曲线**。

### 5.2 五款硬件与两类互联参数库（内置精确常量）

| 硬件选项 | 架构 | 可用显存 (`nvidia-smi`) | HBM/GDDR 带宽 | BF16 / FP8 / FP4 稠密 TFLOPS | 机内互联（单向 / 双向） |
| --- | --- | ---: | ---: | --- | --- |
| **H800 SXM** | `sm_90` | **79.65 GiB** (80 GB) | 3.35 TB/s | 989.5 / 1,979 / — | NVLink 4：200 / 400 GB/s |
| **H20 (96 GB) SXM** | `sm_90` | **95.58 GiB** (96 GB) | 4.00 TB/s | 148 / 296 / — | NVLink 4：450 / 900 GB/s |
| **H20-3e (141 GB) SXM** | `sm_90` | **140.40 GiB** (141 GB) | 4.80 TB/s | 148 / 296 / — | NVLink 4：450 / 900 GB/s |
| **RTX PRO 6000 Blackwell** *(Server / Workstation 可选)* | `sm_120` | **95.59 GiB** (96 GB GDDR7) | 1.60 / 1.79 TB/s | 468 / 936 / 1,871 *(WS: 504 / 1,008 / 2,015)* | **PCIe Gen5 x16**：64 / 128 GB/s *(无 NVLink；有效 P2P ~52 GB/s，跨 Root ~30 GB/s)* |
| **B200 SXM** | `sm_100` | **179.06 GiB** (180/192 GB) | 8.00 TB/s | 2,250 / 4,500 / 9,000 | NVLink 5：900 / 1,800 GB/s |
| **B300 SXM** *(Blackwell Ultra)* | `sm_103` | **268.59 GiB** (288 GB) | 8.00 TB/s | 2,250 / 4,500 / **13,500** | NVLink 5：900 / 1,800 GB/s |

- **互联选项**：
  - **机内 NVLink**（随所选 GPU 自动匹配代数与有效 busbw；选择 Pro 6000 时自动切换为 PCIe Gen5 P2P 并标注开关/跨 CPU 拓扑差异）。
  - **400Gbps RDMA（IB NDR / 400GbE RoCEv2）**：单 NIC 线速 `50 GB/s` 单向（有效 NCCL 净荷 `~44 GB/s`），提供子开关 **`8-rail（1 NIC/GPU，每节点 400 GB/s 单向）`** 与 **`共享 NIC（1–2 NIC/节点）`**，用于跨机 `Ring SP` / `AllGather-KV` 或无 NVLink 机间通信建模。

### 5.3 解析显存模型与核心交互曲线

#### 精确组件显存拆解公式（按单卡峰值估算）

$$
\text{VRAM}_{\text{peak}} = \max\!\big(\text{Stage}_{\text{encode}},\; \text{Stage}_{\text{denoise}},\; \text{Stage}_{\text{vae\_decode}}\big) + M_{\text{runtime}}
$$

- **权重项（精确字节级）**：
  - DiT Core `20.113B`（BF16 `37.50 GiB` / FP8 `18.73 GiB` / NVFP4 `10.54 GiB` + ~1.0 GiB FP32 岛），按 `TP × FSDP/HSDP` 切分；开 Layerwise/DLO 时仅计 `resident_layers / 50` + `2` 个流式预取槽（~1.5–2.5 GiB）。
  - AdaLN `13.010B`（BF16 `24.23 GiB`）：开启 Online/Cached AdaLN 后降为 `0.07–1.36 GiB` 缓存。
  - Text Encoder（`Qwen3-VL-32B` 运行时裁剪 50L+ViT `25.753B`）：BF16 `47.97 GiB` / FP8 `23.98 GiB`，按 `Encoder-Fold / TE-TP` 切分；开 `text_encoder` 层级卸载时降至 `~2 GiB` 活动缓冲。
  - Video VAE（`2.604B`，运行时 BF16 36L ViT 解码器 `4.51 GiB` + FP32 编码器 `0.67 GiB` = `5.19 GiB`）+ Audio VAE（`0.56 GiB` FP32）。
  - 特殊模型增量：VDN-H3 加 `+4.3 GiB`（BF16）/`+2.2 GiB`（FP8）DeltaNet 分支；Dual-Partition (`fl2va+ref2va`) 叠加第二份 DiT。
- **动态激活与通信缓冲**：
  - DiT 单请求激活峰值由 SwiGLU 主导：$115.5\text{ KiB/tok} \times B_{\text{active}} \cdot (N_{\text{total}} / S_{\text{sp}})$；叠加 Ulysses 流水 All-to-All 缓冲（$84\text{ KiB/tok} \times B_{\text{active}} \cdot N_{\text{local}}$）或 Ring 双缓冲（$56\text{ KiB/tok}$）。
  - Video VAE 解码峰值：默认 tiled batch（768p ~4.2 GiB，2K ~9.5 GiB）或 `memory/exact` 逐 tile（~0.2 GiB）+ FP32 RGB 拼接缓冲（$1.7 \times 3 \cdot F_{\text{aligned}} \cdot H \cdot W \cdot 4\text{ B}$）。
  - 固定运行时与碎片开销：CUDA/cuDNN/NCCL 底座 `2.0–3.5 GiB` + PyTorch 分配器碎片系数 `α`（初始按 SGLang/vLLM 15+ 条实测锚点标定，第 2 步用各卡实测 NVML 数据精细回归）。

#### 4 张核心曲线视图

1. **曲线 1：显存（GiB/GPU） vs. 并发请求数（`C = 1..16`）**
   - 内置 3 种并发语义切换：**① 固定卡池 DP 多副本**（并发越多 → 单副本卡数越少 → 单卡权重/显存呈阶梯跃升）、**② vLLM Step-Execution 打包合批**（激活显存随 `C` 线性爬升并标出 OOM 交点）、**③ FIFO 排队**（显存平稳、标出排队等待倍率）。
2. **曲线 2：显存（GiB/GPU） vs. 视频大小**
   - 支持切换横轴为 **时长（`4s → 20s`，固定分辨率）** 或 **分辨率（`480p → 544p → 768p → 1080p → 2K`，固定时长）**，同时在 Tooltip 显示对齐帧数 $F_{\text{aligned}}$、潜帧数 $F_{\text{lat}}$ 与总 Token 数 $N_{\text{total}}$。
3. **曲线 3：显存（GiB/GPU） vs. GPU 个数（偶数卡 `2, 4, 8, 16`）**
   - 展示随偶数卡扩展，TP / FSDP / HSDP / Encoder-Fold 对权重显存的压缩与 Ulysses/Ring 对激活显存的摊薄，并在 `8 → 16` 卡处标注机内 NVLink 到 400Gbps RDMA 的跨机边界。
4. **曲线 4：估算 `frame/s` 性能曲线（同 3 组横轴）与第 2 步实测叠加层**
   - 第 1 步先基于 Roofline（计算 / HBM 带宽 / NVLink 或 RDMA 通信 / PCIe Offload 带宽）+ 公开 InferenceX/SGLang/vLLM 实测锚点给出理论 `frame/s` 曲线（明确标注为 `Analytical Estimate`）。
   - 第 2 步实测完成后，直接往 `calibration_data.json` 灌入真实数据，在每条曲线上叠加 **实测散点 + 校正后拟合曲线 + 误差带**。

---

## 六、第 2 步：多卡实测 `frame/s` 与显存校正执行方案

当你提供 H800 / H20 / Pro 6000 / B200 / B300 机器接入方式后，按以下标准化流程执行：

1. **统一评测契约（零口径漂移）**：
   - 固定使用 `third_party/InferenceX/video-generation/specs/h3-v2.yaml` 的 prompt 集与随机种子，禁用跨请求 conditioning cache，先跑 1 条 disjoint warmup 请求再采集 `N` 条正式请求。
   - 每条 case 落盘标准化 JSON（`minimax-h3/benchmarks/results/<gpu>/<run_id>.json`），记录：
     - **吞吐与延迟**：`total_frame_per_s`（$= F_{\text{aligned}} / t_{\text{E2E}}$，多并发时为系统总产出帧/秒）、`per_gpu_frame_per_s`、`denoise_frame_per_s`、`vsec_per_gpu_hour`、分段耗时（`encode_s`, `denoise_s`, `vae_decode_s`, `mux_s`）、`p50 / p90` 延迟。
     - **显存与系统开销**：`nvml_peak_vram_gib`（按 100ms 采样全进程峰值）、`torch_max_allocated_gib`、`torch_max_reserved_gib`、`host_rss_peak_gib`、`gpu_power_avg_w`、`frames_per_kwh`。
     - **环境元数据**：引擎 commit SHA、CUDA/FlashInfer/cuDNN/NCCL 版本、GPU 驱动与 PCIe/NVLink/RDMA 拓扑（`nvidia-smi topo -m` + `ibstat`）。
2. **显存模型校正闭环**：
   - 将所有实测 `(predicted_vram, nvml_peak_vram)` 对照回归，按引擎 × 硬件拟合 3 个校正参数：PyTorch allocator 碎片系数 `α`、CUDA/NCCL 固定底座 `M_runtime(gpu, world_size)`、以及 Offload/DLO 瞬态缓冲余量，目标将计算器预测误差收敛至 **±5% 以内**。
3. **双轨画质校验（防止无效提速）**：
   - **Track A（同引擎同种子）**：针对所有 Training-Free 稀疏与缓存配置，计算相对 Dense 基线的 `PSNR / SSIM / LPIPS` 与 32 kHz 音频 `Mel 余弦相似度`，并自动导出关键帧拼图 + 4× 局部放大 + 差值热力图。
   - **Track B（跨引擎与后训练权重）**：针对 FastH3 / VDN-H3 / Turbo / pi-H3 / Pika，记录 VBench 关键维度、音画同步（DeSync / 波形对齐）与人工抽检样片对比。

---

## 七、请你确认第 0 步清单（确认后我立即启动第 0 步 → 第 1 步）

1. **官方 Baseline Submodules（必选 4 个）**：
   - `sgl-project/sglang`（SGLang Diffusion 最新 `main`，替代不含 H3 的 `sglang-omni`）
   - `vllm-project/vllm-omni`（最新 `main`）
   - `SemiAnalysisAI/InferenceX`（评测规范与 Prompt 集）
   - `MiniMax-AI/MiniMax-H3`（官方模型配置）
2. **SOTA 魔改 Submodules（建议选 `O1–O4`，请确认是否追加 `O5 LightX2V`、`O6 Veda/Miowtion`）**：
   - `O1 FastVideo`、`O2 vdn-minimax-h3`、`O3 Spark-H3`、`O4 NVlabs/Sana@sol-engine`
   - 是否需要追加：`O5 ModelTC/LightX2V`（为了测 Turbo-SLA）、`O6 veda-sparse/Miowtion`（为了测 Veda-Sparse）？
3. **第 1 步计算器补充偏好**：
   - H20 默认同时提供 **`H20 (96 GB)`** 和 **`H20-3e (141 GB)`** 两个选项，RTX PRO 6000 默认用 **Server Edition（96 GB, 1.60 TB/s）** 并支持切换 Workstation Edition；
   - GPU 个数横轴默认展示偶数卡 **`2, 4, 8, 16`**（`16` 卡自动展示 400Gbps RDMA 跨机效果），并在单卡可装下时可选查看 `1` 卡锚点。
