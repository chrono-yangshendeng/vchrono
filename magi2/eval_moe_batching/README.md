# MAGI-2 · Multi-Head MoE 与真 In-Step Batching

[单文件离线报告](index.html) · [引擎及数值路径审计](audit.md) · [主对照](initial.csv) · [全部批次](measurements.json) · [逐步事件](steps.csv) · [分布](distributions.csv) · [逐卡逐层](layers.csv) · [媒体指标](quality.csv) · [同价成本](cost.csv) · [原始轨迹](raw/) · [运行环境](sessions/)

下载 HTML 后本地打开，不需要网络或服务器。可以看 16 步时间线、切换专家分布、按单价重算成本、放大原生关键帧、播放同步对照、选择音轨和导出 CSV。

**阶段结果，不是 B1–8 全矩阵。** 2026-12-31 UTC 的弹性分配在第二次 Sol D3 + S5 B2 推理中被抢占。[未完成记录](raw/perturb_mixed_540p10_sol_s5_b2_r0/failed.json)没有 OOM 证据，不计入性能、容量或质量。可校验的 16 步记录共有 **9 批、18 支视频、2,250 帧、4,354 个四卡 NVML 采样时刻**。[验收清单](verified.json)保留目标潜变量字节摘要。另有一次 2 步原生分组检查、一次 4 步打包试跑和一次真实时间表前缀剖析，三者均不进入生产吞吐。

## 实测回答了什么

4× GB200，NVFP4 Mixed 隔离变体，FA4，Cache Off，540 档 10 s（896×512，12.5 fps，44.1 kHz 立体声）。P02 是 B1 性能锚点；B2 加 P01，B4 再加 P04、P07。独立噪声、独立音文、同一步共享专家；CFG 关闭，实际用户数就是 DiT batch。一次预热后测量，不把改了邻居种子的复验算成同种子热复测。

| B | 墙钟 s | P50 / P95 s | 单步 ms | Attention ms | Routed ms | 通信 ms | Routed / B1 | video-s/GPU-h | 每卡增益 | 峰值 GiB | W/卡 | kJ/视频秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 24.524 | 24.524 / 24.524 | 1458.85 | 814.20 | 279.81 | 128.62 | 1.000 | 366.99 | 1.000× | 113.00 | 1112.02 | 10.890 |
| 2 | 48.437 | 48.401 / 48.437 | 2915.25 | 1634.51 | 544.81 | 273.56 | 1.947 | 371.62 | 1.013× | 117.77 | 1128.98 | 10.927 |
| 4 | 95.607 | 95.555 / 95.607 | 5792.55 | 3288.54 | 1090.46 | 467.09 | 3.897 | 376.54 | 1.026× | 128.23 | 1129.61 | 10.787 |

对照四个相同提示和种子的独立推理之和为 98.089 s，合批 95.607 s，端到端仅省 2.483 s；对应 1.026×，没有显著的权重摊销红利证据。交互服务优先 B1。另测的 [Sol D3 + S5 B2](raw/packed_mixed_540p10_sol_s5_b2_r0/) 用时 49.576 s、363.08 video-s/GPU-h、138.53 GiB、7.838 kJ/视频秒，每卡实际 680 次 Sol 与 180 次非视频缓存回放。这是本进程首次启用稀疏后端的观测，无同组 B1 和热复测，不能据此判断稳态快慢。

![单步算子](charts/01-step.png)

### C1 · 不用槽位比例替代 GPU 时间

- P02 的视频、音频、文本分别为 57,344 / 431 / 588 token。每头 top-8 选 256 专家，平均 `58,363 × 8 / 256 = 1,823.84375` 次分配。每卡 36 层 × 4 头 × 256，四卡 147,456 个专家槽。按原生头内 ID 统计，排除 SP 尾行。第 5 次更新 P10/25/50/75/90/99/Max = **96 / 388 / 1,051 / 2,233 / 4,147 / 13,093 / 50,491**，Max/P50 48.04×，空槽 1.28%。[两步 × 四卡完整数组](raw/profile_mixed_540p10_fa_off_b1_r0/)分视频、非视频和填充，逐头检查总分配数。
- 16 步独占时间：Attention 55.81%，Ulysses 5.99%，Router + 暴露的 EP 通信 4.00%，routed 专家路径 19.18%，其余 15.01%。每步取同步时长最长的 rank；嵌套 event 轨迹相邻段不重复计时。采样、直方图和 CUPTI 分开；[独立 Kineto 记录](kernels.json)第 5 次更新 rank 0 有 4,579 个 CUDA 事件，FA4 672.29 ms，W4A4 FC1/FC2 154.49 / 49.04 ms，W4A16 16.64 ms。**纯专家核 220.17 ms**，不等于含排序、量化、反排布及合并的同一步 255.18 ms，更不是整个 MoE 分支时间。多流核时不能直接相加作为墙钟。
- [单卡显存账本](sessions/mixed_s0_20261231_174216.rank0.json)：去重后的路由权重码 54.00 GiB、量化元数据 6.75 GiB、其余 DiT 张量 34.60 GiB。105 GiB 不是每层要读的路由权重。参数常驻也不说明 DRAM 只读一次。W4A4 全局乘数 64，微块尺度动态。隔离变体的名义范围为 ±42；第 5 步 144 个卡层中有 2 个测得视频激活峰值超过 42，最大 91。存在截断风险，不能将该配方说成与原生动态尺度等价。
- [NVIDIA 规格](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)按单卡非结构稀疏峰值 2.5/5/10 PFLOP/s 和 8 TB/s 算出的 312.5/625/1250 **是 FLOP/byte**。设 D=512、I=2048、W 为单专家权重与必要尺度字节数，权重流量交点 `M* = W × P / (6DI × BW)`。BF16 312.5，FP8 314.3，W4A4 351.6，W4A16 87.9 tokens/expert。按同一次路由进行敏感性分析，不是另外三种精度的实测。
- 第 5 步全序列 34,427 槽（23.35%）低于 W4A4 交点，仅承载 1.79% 的分配。Mixed 实际分支的低槽位占比为视频 25.63%、音文 89.90%。[条件模型](roofline.py)按 `max(W/BW, 6MDI/P)` 给每层每卡的活跃专家分配实测子调用时间，约 **9.28%** 分到低负载专家。该估计没有把激活、缓存命中、重复取权重、tile 浪费和启动开销当作已测的 DRAM 计数。混合分组的 kernel 本身不能给出每个专家的真实耗时。
- [预测](roofline.json)：保持路由负载比例，权重每个活跃专家只计一次，其他路径线性增长，按 B1 早期和稳态实测时间加权。B2/4/8 的专家时间比分别为 1.931 / 3.809 / 7.579，单步吞吐增益为 1.0067 / 1.0092 / 1.0102×。前两点实测时间比相对模型偏差 +0.84% / +2.31%。这是只看权重复用的乐观情景，不是所有实现都不能超过的硬上限。**没有 B8 实测值。**

![专家分布](charts/02-experts.png)

### C2 · 不能把同批隔离和跨 B 一致混为一谈

[原生分组](raw/native_mixed_540p10_fa_off_b2_r0/rank0.json)两请求各两步，DiT 输入为 58,364、58,364、58,244、58,244。[真 B2](raw/packed_mixed_540p10_fa_off_b2_r0/rank0.json)每步一次 116,608 行前向；[真 B4](raw/packed_mixed_540p10_fa_off_b4_r0/rank0.json)前缀和 `0,58363,116605,174843,233079`，仅一行填充，注意力有效配对 13,581,466,673，而不是无隔离的 54,325,820,241。全计算步每卡 36 次 routed 调用、72 次 EP、80 次 Ulysses。[源码行号、Omni 入口拒绝、缓存隔离与精度细节](audit.md)。

1. 固定 P02 和形状，仅将同批其他请求的种子加 10,000。在 Dense B2/B4，邻居的 MP4 均改变，P02 的视频/音频潜变量与 MP4 均逐位相同，PSNR ∞、SSIM 1、LPIPS 0，PCM/STFT 余弦均约 1。这不是对任意提示、长度和缓存模式的证明。
2. 固定各自种子，按 B=1 独立推理对照混装。六对 [全帧分数](quality.json)中 LPIPS 0.0894–0.2106，中位数 0.1624，画面不同，**不通过严格数值等价**。P02 B4 的视频相对 L2 为 43.93%。这不能单凭一对成片归因于某个 kernel，也不能据此断言有邻居语义泄露。
3. 逐张检查原图：[鼓手](media/P01.png)的背带、塔位，[追骑](media/P02.png)4.88 s 的拱洞和雨棚，[交叉](media/P04.png)的柱后遮挡与步态，[票根](media/P07.png)的纸边和印章有差异。抽帧未见其他场景主体混入，LUNA 27 仍可读。这不能证明整个视频绝无退化。

**[P02 追骑三轨 MP4](media/P02.mp4) · [P01 鼓手三轨 MP4](media/P01.mp4)**。左、中、右和音轨 1、2、3 对应 B1、B2、B4。每段 125 帧，三条独立 AAC 轨逐包哈希与各自原片一致。原片按 FFmpeg 全帧 YUV PSNR/SSIM、RGB LPIPS Alex v0.1 评分；PCM 共同区间 44.1 kHz 立体声，STFT 幅度使用 40 ms Hann 窗、10 ms 步距，不对齐相位。潜变量 L1/L2 是每个 token 的通道向量范数，另报逐元素 MAE、MaxAbs、RMSE、整体相对 L2。

### C3 / C4 · 口径及未测范围

[算子缩放](charts/03-scaling.png) · [延迟/吞吐](charts/04-latency.png) · [显存/电耗](charts/05-resource.png) · [统一成本图](charts/06-cost.png)

- 从准备好的请求进入管线到最后一个 MP4 封装完成，含条件编码、Euler、解码及写出；不含加载、预热、回传、验证或评分。分位数是该批各请求封装结束时刻的经验逆 CDF，不能用来承诺服务尾延迟。每卡视频产出 `请求总秒 × 3600 / (GPU 数 × 墙钟)`；帧率取 ffprobe 实际帧数。单卡显存取所有卡所有定时样本中最高值，卡均功耗取算术均值，电能按真实时间间隔阶梯积分。100 ms 为目标；最大间隔 232.30 ms。RSS 是进程树之和，可能重复计算共享页。
- 成本 `GPU-s/video-min = GPU 数 × 墙钟 × 60 / 请求总秒`，再乘 `USD/GPU-h ÷ 3600`。[读取历史实测](baselines.py)，不使用计算器的预测填空。H3 并发分母是 JSON 的真实 `wall_s`，不是平均延迟。B200 优先同形状第二次，LPIPS 参考及哈希不一致的情况逐行标明。历史单请求缺 P95 时留空。
- A 轮 P02 10 秒 MAGI-2 Mixed D3 S5 为 3,202.07 GPU-s/min，H3 SubBlock + Cache 为 593.50，即 5.40×；两模型 720 档分别为 1280×720@25、1280×704@24。H3 并发流是 1344×768@24、5 秒。**不能用本次低帧率 540 档声称对 H3 已追平。** 已有 8× B200 的双副本记录不是 GB200 新结果。
- 缺失：B8、720 档、FP8 矩阵、未覆盖的 Sol 和 S5 条件、同种子热复测、相邻 OOM / KV 轻量控制、GB200 双节点并发。`initial` 是隔离测量中的单轮观察；`scaling` 仅接纳同形状成对的正式复测。空集合表示未取得对应证据，不是 0、OOM 或负结果。

## 复现

只做本地复核：Python 3.12、NumPy、Matplotlib（苹方或 Noto Sans CJK SC）、Pillow、imageio-ffmpeg、Playwright Chromium 和 `ffprobe`。原片评分另外使用 CPU PyTorch 2.10.0、torchvision 0.25.0、lpips 0.1.4、AlexNet ImageNet 权重与 OpenCV。`FFPROBE` 可指向独立二进制。下载版不需要安装依赖。

```bash
python -m unittest test_packing
python analyze.py
python verify.py
python charts.py
python build.py
python test_web.py
```

真机重跑使用空的共享目录 `TRACK_C` 和专用本地 NVMe 目录 `C_LOCAL`，不要用发布目录做输出。先复用与 [inputs.json](inputs.json) 锁一致的快照及 [A 轮环境](../eval_complex_h3/README.md)，不随报告分发权重、原始私有日志或环境。将权重快照放在 `$TRACK_C/weights`，子目录为 `base`、`text_encoder`、`turbo_vae`、`vae`、`ear_vae`，含 `manifest.json`。将固定引擎置于 `$C_LOCAL/repos`，修正过 LSE 并经哈希校验的 Sol 包在 `$C_LOCAL/sol_attn_lse`，ffmpeg、ffprobe 在 `$C_LOCAL/bin`。运行者须先核实节点、登记并复读所有卡位，确认四卡均为 0 MiB、0% 且无计算进程。**不要开启大规模 CPU 锁页。** 每个节点仅在持有有效预约时运行 GPU 命令，结束后复核 GPU 并归还。

```bash
export TRACK_SLOT=0
python check_env.py --freeze inputs.json
CUDA_VISIBLE_DEVICES='' python check_env.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$C_LOCAL/repos/vllm-omni" "$OMNI_PYTHON" omni_probe.py
export CUDA_VISIBLE_DEVICES=0,1,2,3
python run.py full                     # only prints the planned workload
python run.py pilot --confirmed
python run.py full --confirmed
```

`check_env.py` 不下载模型，逐文件 SHA-256 校验后写本地 `stage/ckpt`。`run.py` 用专有锁和四个独立子进程，每条直接写共享存储，显存失败后重启本副本并查找整数边界。若中断发生在批次内部，核对进程已退出、旧目录未完成、明确为非 OOM，且重新预约后才可用 `--retry-error <id>`；它会留存旧现场，拒绝覆盖完整记录。`--filter` 接受显式 ID 列表。`--confirmed` 是人工准入的后置条件，不是自动占卡。

数值与低载荷分解的追加控制（本档案未取得对应真机结果）：`python run.py stable --confirmed` 用固定行分块及更宽的量化范围；`python run.py replay --tier mixed --confirmed` 或 `--tier fp8` 在独立前缀中重放低/高负载子集。分开重放改变并发和调度，不能把结果当作原 grouped 核的逐专家追踪。DP 需在两个已预约的独立节点分别设 `TRACK_SLOT=0/1`，同一共享根、相同未使用的 `--pair` 标识、实测优选的批量和配方，同时执行 `python run.py dp --seconds 10 --sol --s5 --batch "$B" --pair "$PAIR" --confirmed`。需要系统时钟同步；脚本记录启动偏斜并拒绝无重叠的对照。

离线计算时按共享相对路径放回完整的 `raw/`、`sessions/` 与 `omni_guard.json`。原片和潜变量文件不在 Git；仅有它们时才执行 `python score.py` 和 `python verify.py --native --write`。`bundle.py` 按白名单分别输出 `metrics`、`quality` 和 `clips` 单文件归档。重新生成分析、评分与图表后再构建 HTML。各数值控制与热复测的输出 ID 独立，不与本次样本混算。
