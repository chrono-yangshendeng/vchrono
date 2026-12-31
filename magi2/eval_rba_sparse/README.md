# RBA-MAGI-2 与 SparseEngine · B1

[离线交互报告](index.html) · [结论与限制](results.md) · [逐请求 CSV](measurements.csv) · [逐对质量 CSV](quality.csv) · [原始计时](raw/) · [进程组与版本](runs/) · [关键帧](sheets/) · [多音轨对比](grids/)

下载 `index.html` 后直接在浏览器打开。页面包含视频预览、图表、原始 JSON、CSV、输入与配置，不需要联网；文献和仓库链接例外。看样时可换任一格、选择唯一音轨、逐帧定位或遮标重排。预览是 512×288 代理，不用于计算质量指标。四宫格为 1920×1080，选音轨 1–4 分别是左上、右上、左下、右下，使用原片 AAC。所有片段均为**生成视频**。

本地保存 38 个四宫格，GitHub 精选 19 个，覆盖全部 12 条难例和单列的 15 秒穿窗实验；单文件 HTML 可离线播放全部组合。5 / 10 / 15 秒原片按 126 / 250 / 378 帧计分，四宫格和预览截至请求时长（125 / 250 / 375 帧）。[15 秒八卡对比](grids/P02_15s.mp4)与[四卡 FP8 首条和复测](grids/P02_15s_four.mp4)的分数见 [extensions.json](extensions.json)，不混入 12 条中位数。预实验样片另存。

## 从哪条数据查起

- [候选矩阵与原文](matrix.json)由 [matrix.py](matrix.py) 从 [A1](../eval_complex_h3/prompts/manifest.json) 和[夜市](../scripts/vivid_prompt.txt)生成。候选项不等于成功项。`raw/<id>.json` 记录请求、时间戳、`ffprobe`、码流 CRF、每秩指标和 `csv.gz` 指针；视频与 trace 由 SHA-256 关联。[summary.json](summary.json) 仅汇总正式轮单副本成功请求。[paired.json](paired.json) 保留配对差和重测哈希。`_prime` 是进程重开后再次做的完整 16 步形状预热；每个 `_repeat` 都有同一运行 ID 中更早的 `repeat_of`。双副本计时和采样另见 [dual/](dual/)。
- [机器](machine.json)：`B200-R` 是资源池名，驱动报告 `NVIDIA L20A`、10.0、183359 MiB/卡、1000 W；八卡全互联 NV18。x86_64、256 逻辑核、约 2 TiB RAM。**不要按机器名推断 SM103。** 计时以原生 50 / 126 / 250 / 378 帧为准。540p 是模型选项名，实际 896×512 @12.5，10 秒 125 帧。2 秒和策略检查的 4 秒沿用 5 秒穿窗文本，不评测其指令完整度。
- [预实验](pilot/)使用同规格的早期环境。原版加载后在恢复 Qwen 时 OOM；改逐层编码后 10 秒又在专家激活处 OOM。后续基础设施中断使该次 Dense 10 秒只记录到第 2 步。[时间线](pilot/interruption.json)不推断原因。保留两条有效 5 秒原片、失败摘要和采样作证；恢复后重新进行同机主测，两轮不拼接。
- [A1 数据](../eval_complex_h3/measurements.csv)取 P02 同提示词和难例；[首轮](../summary_measured.json)取标准样例成功记录，若有 `e2e_with_mp4_s` 则采用该值；[旧 H3](../../minimax-h3/benchmarks/gb200_e.md)取独立 JSON 的 DP1/C1 三请求平均、计时段 NVML。A1 H3 1280×704；旧 H3 1344×768、U8 跨两节点且只有 5 秒。均为 24 fps、49 更新，并非同 FLOPs 基准。
- [公开参照](external.json)把去噪、管线和计封装结果分开。SGLang 团队公开的 B300 10 秒数据为 **4 卡**，另有 RBA 团队报告的 8 卡去噪对照；不从这两项推算 8 卡 E2E。

## 精确执行路径

引擎提交、模型 revision 和全部采样请求在 [matrix.json](matrix.json)，输入文件的大小与哈希在 [checksums.json](checksums.json)。[运行器](run.py)对每个组启动独立进程，检查卡号、独占锁和物理空闲；不代替共享资源的人工登记。`NCCL_NVLS_ENABLE=0`、`NCCL_ALGO=^NVLS`、`PYTORCH_ALLOC_CONF=expandable_segments:True`、`MAGI2_DISABLE_QUACK=1`、cuDNN ≥9.15，批量、并发、DiT TP、DP、Ring 均为 1（双副本单列）。16 步、seed 42，不改写提示词。完整单副本顺序和各批次实测开关见[按进程复现](sessions.md)。

| 计量条件 | 固定值或例外 |
|---|---|
| 硬件 | 单机 8 卡或同机前 4 卡；池名 B200-R，驱动 NVIDIA L20A 580.105.08，SM100，183,359 MiB / 卡，功率上限 1,000 W，NV18 全互联；x86_64，256 逻辑核，主存约 2 TiB |
| 请求 | 文生视频，16:9，1280×720 @25 fps，2 / 5 / 10 / 15 秒为 50 / 126 / 250 / 378 帧；预览 896×512 @12.5 fps，125 帧。4 秒 102 帧仅检查原版策略 |
| 进程预热 | seed 11 的独立短文本。RBA、Omni 为 2 秒 2 步，八卡 RBA 预热使用 Dense；SGLang 为 4 步、禁跳算，FA 2 秒、Sol 5 秒。不计入请求。另列的同形状首条及复测为完整 16 步 |
| 编码与校验 | H.264 CRF 18，AAC 双声道 44.1 kHz；RBA / Omni 用相同 FFmpeg 命令，SGLang 自行封装。以 ffprobe 解码计帧、核对画布、帧率和音频时长，另查 x264 SEI |
| SGLang 服务 | `--use-fsdp-inference false --warmup-mode off --disable-conditioning-cache --pin-cpu-memory false`；`SGLANG_MAGI2_SM103_EP_OVERLAP=1` 仅为传入开关，不能据此判定执行 SM103 内核。请求 `guidance_scale=1`、`output_compression=64`，FA / Sol 的 quality 分别为 lossless / high |

| 代码 | 组件与调用参数 | 分片、驻留及边界 |
|---|---|---|
| Stock / StockD / StockV / StockP | RBA `b300` + `stack9`；依次为默认 `auto`、Dense off、Dense v5、显式 Protect | 仅改为原仓逐层 BF16 Qwen；DiT 与策略未改。SP=EP=8。原始整模型恢复用 `B1_NATIVE=1`，只在预实验使用 |
| D / V | `--b300-step-cache dense --sparse off --b300-fa4-rebalance off / v5` | 兼容树，40/40 层，SP=EP=8。真实调用、校准计划、转移行数、各步时长在 `evidence.ranks` |
| H / P | `--b300-step-cache agy_hybrid --sparse off / protect --b300-fa4-rebalance v5` | F0B0，40 层 KV 各 1/8；跳视频 5,6,8,9,10,12,13,14（零起算），音文逐步更新。log-SNR 外推 0.80、上限 2、反馈 0.70 |
| P15 | P 的独立宽表变体 | 上游 2,048 个 K 块限制另测；宽表至 4,096，未重新搜索预算。H、P15 的 15s 另以 `B1_EP_TILE=32768` 减小 gate 中间张量。不能写作官方支持 |
| L / LX / HX | L 和 LX 为 `s8_legacy` F2B2 完整复制 KV；HX 为 Hybrid F0B0；三者均关闭 v5 | 真实 legacy 用 cache-dit 1.5.1、一阶、gain 0.65、反馈 0.7；容量对照在每秩 36 个专家层中等距取 18 层，经普通 CPU 内存逐层搬入共用设备槽，初版尝试整组锁页时即失败。LX 对 HX，不能拿 LX 对常驻 H 归因 |
| R4B | `--kernel-backend hopper --hopper-tier fp8_4g` | SP=EP=4，36 个 FP8 专家层，其余线性层 BF16，ZeRO 分片，KV gather，32k 分块，逐层 TE、VAE 按需；不支持八卡 v5 或 Protect |
| O / OX / ON | vLLM-Omni `flashinfer_cutedsl`，专家 BF16 / `mxfp8` / `nvfp4_per_token` | U=SP=EP=8，TE TP8、VAE tile 8，eager，在线打包 BF16 源权重，非 DAGroup NVFP4 文件。OS / ONS 分别再选 SOL_ATTN。BF16 超长分块见下 |
| S / SO / SF / SU | SGLang BF16 常驻 / 条带 / Sol D3 + S5 / Sol D0 + S7 | U=SP=EP=8；S、SF、SU 40/40，SO 32/40 permanent strided、prefetch 1。TE 逐层，其余按组件。Blackwell FP8 和 Mixed 的原版校验要求 EP4 |
| S4B | SGLang `nvfp4_cost` + Sol `tau=1, dense_steps=3, kv_splits=auto` + `magi2_s5` | U=SP=EP=4，TE 逐层，5 / 10 秒 40/40 层。15 秒常驻两次 OOM，R32 被拒。前 2 步 W4A16，随后视频 W4A4、受保护区间 W4A16；多模态层和非视频模态保留 BF16，BF16×3 router。两个 4 卡副本另用独立 HTTP、调度和分布式端口，测量窗口前做屏障 |

R4G / S4G 是预留的 GB200 候选配置，本轮没有启动，不进入分母。四卡 RBA 的 `grouped_moe_fp8_forward` 在固定提交中调用 [down store 和 top-k 归并](https://github.com/DAGroup-PKU/RBA-MAGI-2/blob/8745c3ca7bc9d9e8e7beca6e0e802b53a0c9f77e/inference/backends/hopper/triton_moe_quant.py#L1910-L1949)。同一源文件虽有 `atomic_add`，不能因此把实测到的复测差异归因于它。

[port.py](port.py)只从固定的原版源码生成独立目录，不伪造硬件能力。选择性放宽 10.0 的 mHC9 / router / gate / Neon / FA4 / Protect 条件，保留行数和形状校验。`auto` 仍按原策略解析；只对显式请求开放 Protect。H 和 P 使用匹配的长序列交换空间，超出 Neon 行数范围时只分配 FA4 用的对称缓冲区。超过 163,840 行的 Long Neon 先全局路由，再分 65,536 行投影，恢复逆置换后统一 top-k 归并。15 秒另在 `_combine` 32 位下标越界前切块。`B1_TILED=0` 可关闭 Long Neon 分块复现预实验压力，不用于生产。Hopper 的 FA2 顶层导入在无 FA2 环境改为 cuDNN 优先、FA4 回退；实际回退见逐秩计数。

两类切分互不替代。15s 每秩行数超过 32,767，不走 Long Neon；在 EP 全交换后对 `ap_gatedirect` 的路由结果按行切分，65,536 行 gate 输出需要 4 GiB，32,768 行需要 2 GiB。`B1_EP_TILE=32768` 仅让 H 和 P15 选择独立的 `-32k` 树。`D/V` 的 15s 仍为 65,536 行。`check_tile.py` 使用第一组专家真实权重、合成输入和 top-8 路由比较两种切分，不把单层验证当成整片一致。

Protect104 沿用冻结的表，不是一次新的搜索：第 3/4/7/11 步的层 6–22，加第 15 步的层 2–37，共 104 次。按视频 token 在 93,600 和 226,800 两端点线性插值，均值预算 0.24。协方差聚类、多代表打分、KKT 分配、256×128 FA4 BSA、未选块均值补偿，音文全密。0.24 是目标预算，不是实测 FLOPs 比例。

Omni 的通用 `_sp_plan` hook 不负责 MAGI-2 的 Ulysses；模型自身解析 SP 组，FlashInfer 校验 U=SP=8、TP=1、禁 HSDP/host runtime。BF16 常驻能跑 10s，原生 15s 在本地专家输出缓冲区 OOM。`B1_FI_TILE=114688` 仅为 O / OS、仅对超过 262,144 行的本地输入分片，保留八卡通信顺序和每行完整 top-8。每秩在不计时的预热层逐元素对照原函数，计时记录 `fi_tiles`。低精度不启用此改造，尤其 NVFP4 的增益与批次有关。

Omni Sol 采用其本地实现，`tau=1`、单 split、保留 LSE；不是 SGLang D3 或 S5。SGLang `magi2_s5` 在 8/10/11/13/14、`magi2_s7` 在 5/7/9/10/11/13/14 复用。D3 和 D0 是 Sol 前置 dense 步数；S7 是该版本公开 preset 中跳算最多的一档，不等于穷尽所有手工掩码或质量最优。服务均关闭预设预热和条件缓存，再单独发一次不计时预热。首组 S 的标准输出中多秩 `print()` 混行，未采用这些 CUDA 数值。所有 SGLang 阶段列统一解析同请求五个原生 `finished in` 秒数，首组保存导出前记录哈希；后续会话用单次写入额外记录逐秩 CUDA 时间及通过全部 Sol 回退检查的步级计数。请求总时钟和 NVML 都由独立上层计量。

`B1_SG_KEEP=32` 是容量补测的永久条带驻留开关，`B1_TRIM_DECODE=1` 在解码阶段内调用 `torch.cuda.empty_cache()` 归还未用的分配器块，不删除活跃张量，不改变缓存策略，耗时计入端到端。`change` 列与图中星号标注有改动的点，以各次 `runs/<run>.json` 的 profile 为准。对比不同驻留条件不能把全部时间差归给注意力。

## 复现

在全新的工作区准备可用的 `gh`、Git、`uv`、CUDA 编译器、Python 3.11/3.12 及开发头文件，`ffprobe` 在 PATH 中。`prepare.py` 要求 Python ≥3.11 和 huggingface-hub。需约 1 TiB 权重空间，另外留出编译缓存及足够的主机内存。若使用已批准的离线镜像，可预先从固定提交归档源代码，按同样的目录结构恢复。依赖快照是来自实测进程的版本列表，CUDA wheel 更换架构须重新检验。

```bash
cd magi2/eval_rba_sparse
export WORK="$(mktemp -d)" OUT="$(mktemp -d)"
python3 prepare.py "$WORK" repos weights envs
python3 bmm_headers.py "$WORK/tmp/flashinfer/.cache/flashinfer/cubins"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$WORK/upstream" "$WORK/rba/bin/python" "$WORK/upstream/tests/b300_shapes.py"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$WORK/upstream" "$WORK/rba/bin/python" "$WORK/upstream/tests/b300_backend.py"
```

`WORK` 在本地高速盘，`OUT` 应将上例的临时目录替换成新的持久化共享目录，不能指向发布资料。实测使用的是预置环境 + 确认过的公开快照；`prepare.py` 是重建入口，需所用索引能提供锁定的 CUDA 和预发布 wheel。FlashInfer 0.7.8.post1 没有 `quantization` 入参，因此只从 [1a40e826](https://github.com/flashinfer-ai/flashinfer/tree/1a40e826367b9f0923c3fd18dc03d88633653205/flashinfer/fused_moe/multi_head_latent_moe) 覆盖多头 MoE 子目录和对应 trace 模板。Sol 0.5.0 按 A1 修正 LSE 返回值并校验文件哈希。

SGLang 用另一套 FlashInfer 0.7.8。Mixed 的 W4A16 `moe_sort` JIT 需要同一官方构建的 17 个 BMM 导出头；首次双副本预热无法在线获取校验清单，因此没有计时样本。离线节点可在可联网的机器先运行 `bmm_headers.py <暂存目录>`，同步到上述缓存根再用 `--offline` 复核。清单与各头文件均校验，未关闭 FlashInfer 的版本或哈希检查。

GPU 登记、复读、核验 `nvidia-smi` 为零后，按以下示例做分块单测；再按[逐进程命令](sessions.md)运行。`B1_RESERVED` 是已确认卡号的声明，**不会代为登记**。外层 Python 安装 `psutil` 和 `nvidia-ml-py`。退出时只清理本轮进程组，确认所有本轮 GPU 归零并立即释放登记。切换到四卡组之前先释放不用的卡。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export B1_RESERVED="$CUDA_VISIBLE_DEVICES"
export NCCL_NVLS_ENABLE=0 NCCL_ALGO='^NVLS' PYTORCH_ALLOC_CONF=expandable_segments:True
export MAGI2_DISABLE_QUACK=1
PYTHONPATH="$WORK/sm100-32k" "$WORK/rba/bin/python" -m torch.distributed.run --standalone --nproc-per-node=8 check_tile.py
```

只复测单一档位的示例：`python3 run.py P --only P_P02_10s_720 P_P02_10s_720_repeat`。同一实验恢复时，只有输入、原片与采样校验均通过的条目才跳过。禁止单跑 `_repeat`。若前序已存而复测未完成，应在**新**的 OUT 中重新执行这一对，并保留旧记录。使用 [worker.py](worker.py) 调用 `BackendOptions` / `build_pipeline`；同名 CLI 字段由 [矩阵](matrix.json)给出，原版 `entry.py` 必须额外指定 `--no-enhance --seed 42`。实际会话的完整请求顺序与精确配置见 [runs/](runs/) 及 HTML「配置与记录」。例如仅探测原版拒绝用 `python3 run.py StockP`；四卡常驻边界是 `python3 run.py S4B`。故意触发失败的探针要用独立的 OUT，不与主测结果混写。

四卡 Mixed 15 秒的两次单独探针均以以下请求为唯一目标，各在新进程中执行。预期第一条在加载时拒绝，第二条在去噪时 OOM，均未进入解码阶段。仅在明确复核边界时使用；正常复现不包含它们。

```bash
B1_TRIM_DECODE=1 B1_SG_KEEP=32 python3 -u run.py S4B --only S4B_P02_15s_720 S4B_P02_15s_720_repeat
B1_TRIM_DECODE=1 python3 -u run.py S4B --only S4B_P02_15s_720 S4B_P02_15s_720_repeat
```

## 复核与归档

`raw/` 有 100 ms 目标采样的完整每卡 MiB、mW、利用率、进程树 RSS 和主机余量。RSS 重复计入共享映射；NVML 可含缓存分配器保留的前一请求内存，不能解释成当前活跃张量。`runs/` 分离初始化与失败阶段，只保留白名单化错误证据；OOM 的采样峰值不参与性能排名。`--corpus` 额外校验未提交的完整原片。`export.py` 用于在计算端创建单文件增量快照，不传凭证或原始主机日志。

```bash
python3 records.py
python3 paired.py
python3 sessions.py
python3 charts.py
python3 speech_plot.py
python3 report.py
python3 build.py
python3 verify.py --final
python3 test_web.py
```

有完整原片时，先单独运行 `quality.py --history`、`quality.py --speech --history`、`faces.py`、`diagnostics.py`、`extensions.py`、`media.py --masked`，在查对应关系之前记录观察，再执行 `media.py --force` 与 `details.py`。重新随机排序会改变盲评行序，请另开目录。不要用内嵌代理重算。质量评测沿用 [A1 的实现](../eval_complex_h3/metrics.py)，另在原生 RGB 上计算逐帧 LPIPS Alex v0.1。CPU 环境 Python 3.12、Torch 2.11 / torchvision 0.26、lpips 0.1.4、OpenCV 5.1、NumPy 2.6、SciPy 1.18、imageio-ffmpeg 0.8.2、PyAV 19.1、Pillow 13、Matplotlib 3.11 与中文字体、faster-whisper 1.2.1；MediaPipe 0.10.32 独立环境。离线交互测试需要 Playwright 与支持 H.264/AAC 的 Chrome，可用 `BROWSER` 指定可执行文件。
