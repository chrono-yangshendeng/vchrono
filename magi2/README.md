# MAGI-2 在 4 × NVIDIA GB200 上的视频生成实测

**[打开交互报告](https://chrono-yangshendeng.github.io/vchrono/magi2/)** · **[下载单文件离线报告（ZIP）](https://raw.githubusercontent.com/chrono-yangshendeng/vchrono/main/magi2/magi2-gb200-offline.zip)** · [六宫格视频](https://chrono-yangshendeng.github.io/vchrono/magi2/compare_videos/00_side_by_side_6way_grid.mp4) · [8 条原片与指标](compare_videos/) · [35 条性能记录](results/)

在 4 张 GB200（sm_100，每卡约 185 GiB HBM3e，主机内存 957 GiB）上，用同一段[雨夜夜市提示词](scripts/vivid_prompt.txt)、seed 42 和 16 步生成 10 秒视频。报告可以同步播放任意两条样片、切换音轨，也可跳到火焰、上菜和对白处查看差异。

[![雨夜夜市 2.4 秒的六种推理配置](compare_videos/00_keyframe_flame_2.4s.png)](https://chrono-yangshendeng.github.io/vchrono/magi2/)

| 夜市样片 | 引擎与配置 | 耗时 | PSNR | SSIM | 音频余弦 |
|---|---|---:|---:|---:|---:|
| [01](compare_videos/01_lossless_bf16_vllm_r20.mp4) | vLLM-Omni BF16 R20 | 291.65 s | 参考 | 1.0000 | 1.0000 |
| [02](compare_videos/02_fp8_dense_sglang.mp4) | SGLang FP8 Dense | 245.36 s | 23.89 | 0.8154 | 0.9102 |
| [03](compare_videos/03_fp8_sol_dense_sglang.mp4) | SGLang FP8 + Sol D3 | 177.29 s | 23.52 | 0.8031 | 0.8643 |
| [04](compare_videos/04_nvfp4_mixed_dense_sglang.mp4) | SGLang NVFP4 Mixed | 244.36 s | 22.95 | 0.7857 | 0.8746 |
| [05](compare_videos/05_nvfp4_mixed_s5_sglang.mp4) | SGLang NVFP4 Mixed + S5 | 178.27 s | 23.00 | 0.7865 | 0.8749 |
| [06](compare_videos/06_nvfp4_mixed_sol_s5_sglang.mp4) | SGLang NVFP4 Mixed + Sol D3 + S5 | **136.19 s** | 22.65 | 0.7744 | 0.8684 |
| [07](compare_videos/07_nvfp4_w4a4_s5_sglang.mp4) | SGLang NVFP4 W4A4 + S5 | 175.26 s | 20.08 | 0.7193 | 0.8819 |
| [08](compare_videos/08_nvfp4_mixed_s5_540p12fps_sglang.mp4) | SGLang NVFP4 Mixed + S5，低分辨率预览 | 19.04 s | 16.05 | 0.5968 | 0.5142 |

01–07 为 1280 × 720、25 fps、250 帧，08 请求 540p，文件实际为 896 × 512、12.5 fps、125 帧。六宫格使用 01 的音频，共 249 帧。所有 MP4 均为 H.264 / AAC，44.1 kHz 双声道。文件名中的 `lossless` 指 BF16 参考配置，视频本身有编码损失。

**怎样读这些分数**　PSNR（dB）和 SSIM 比较解码后的画面，预览档先缩放至 720p 并重采样至 25 fps。音频余弦比较公共长度的 PCM 波形。三个指标都衡量与 01 的相似程度，无法直接评价审美、口型同步或对白正确性。每项仅有一个样本，含推理实现与编码差异。

**怎样读耗时**　01 计时到模型调用后 GPU 同步完成，不含封装。02–08 计时从提交到轮询完成，轮询间隔约 1 秒，不含下载。两种方式都排除加载、预热。06 是这组 720p 样片里最快的配置，耗时比 01 少 155.46 秒。跨引擎比值仅供参考。

## 并行与 Offload 配置

[配置索引](parallel_offload.json)把每条样片和每个基准请求映射到对应的并行与卸载策略。打开报告，点击播放器下方的参数或基准表里的配置名，即可查看启动选项。失败记录展示请求时的配置。

四卡测试均配置 SP 4（Ulysses 4）、DiT TP 1、DP 1。常驻层数指每个 rank 在 GPU 保留的 DiT 块数，不能直接换算为显存比例。

| 场景 | DiT 常驻 / 总层数 | 卸载与预取 | 其他并行与通信 |
|---|---:|---|---|
| SGLang · 样片 02–08 与四卡基准 | 40/40 | 文本编码器 0/62 层常驻，每组预取 1 层。VAE CPU 卸载关闭 | Ring 1，PP 1，CFG 并行与 FSDP 关闭 |
| vLLM-Omni · 样片 01 与 [R20 基准](profiles/om_4g_bf16_u4_r20.json) | 20/40 | DLO 交错保留 20 层，另 20 层按需加载 | 文本编码器 TP 4，VAE patch 4，Ulysses All-to-All 用 `copy_engine` |
| vLLM-Omni · [R0 基准](profiles/om_4g_bf16_u4_r0.json) | 0/40 | DLO 逐层加载，不启用交错与保留 | 文本编码器 TP 4，VAE patch 4，Ulysses All-to-All 用 `auto` |

- SGLang 的 `--component-residency` 设置为 `all=component-offload text_encoder=layerwise-offload dit=resident`。四卡服务设置了 `SGLANG_MAGI2_SM103_EP_OVERLAP=1`，仅表示请求启用。只有 [KV 卸载对照](profiles/sg_4g_fp8_sol_kvcpu.json)显式设置 `SGLANG_MAGI2_ASYM_KV_OFFLOAD=always`，该请求仍因显存不足失败。
- vLLM-Omni 两组均使用 `dlo_use_allgather=False`、`pin_cpu_memory=True`。R20 额外开启 `magi2_dlo_striped` 与 `magi2_dlo_retain_resident`。2 秒标准样例从 1,035.52 秒变为 139.45 秒，同时更改了常驻策略与通信后端，无法单独归因。
- [运行日志摘录](log_observations.json)中，vLLM-Omni 提示未应用通用 SP hooks。MAGI-2 的[模型专用并行实现](https://github.com/vllm-project/vllm-omni/blob/1588450c5eb89ad5d6827d4c22f6a9ae36e339a9/vllm_omni/diffusion/models/magi2/parallel.py#L53-L98)在 TP 1 下复用 Ulysses 组做 MoE 头并行。表中记录启动配置，未用通信追踪验证每个算子的实际并行度。
- 单卡 SGLang BF16 预热使用 SP 1、Ulysses 1、TP 1，DiT 和文本编码器均逐层卸载，各预取 1 层。

## 性能曲线与数据范围

[标准样例](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/assets/sample_000.txt)与夜市样片是两组独立请求。标准样例下，NVFP4 Mixed + Sol D3 + Cache-DiT S5 生成 5 / 10 / 15 秒 720p 视频分别用时 48.15 / 135.44 / 284.36 秒，单卡显存峰值为 139.31 / 163.70 / 184.90 GiB。15 秒时显存余量很小。

- [汇总](summary_measured.json)包括 25 条成功记录和 10 条失败记录。4 条有显存不足日志，6 条仅有 HTTP 503。详见[日志观测值](log_observations.json)和[逐次请求](results/)。原始响应中的主机输出目录已替换为相对路径。
- [配置](profiles/)仅保留实际发起并有结果记录的 35 项，按运行顺序和配置分组。[代码版本](revisions.json)按三轮环境记录，[权重清单](results/ckpt_manifest.json)包含模型仓库和修订号。
- 曲线横轴是生成时长。单卡 BF16 的 2 秒预热耗时为 207.49 秒，未进入四卡曲线。没有双卡、GB300 或官方原生实现的完整对照结果。仓库包含[官方实现的测试脚本](scripts/bench_official_magi2.py)，脚本中定义的待测项不计入实测。
- [采样器](scripts/meter.py)约每 100 ms 读取一次 NVML。显存取各卡采样的最大值，功耗取每卡平均值。RSS 是进程树求和，可能重复计算共享映射。

## 本地浏览与校验

下载离线报告并解压后，用浏览器打开其中的 HTML。视频、关键帧与实测数据已嵌入，断网也能查看。也可以保留整个 `magi2/` 目录并打开 [index.html](index.html)。页面使用相对路径加载原片，曲线和表格数据已内嵌。下列命令在仓库根目录运行，无需 GPU。

```sh
python3 magi2/build_report.py --offline
python3 magi2/verify_videos.py --ffmpeg ffmpeg
```

第一条用 Python 3.9+ 标准库从 [report/](report/) 和 JSON 重建页面与离线包。第二条依赖带有 SSIM 和 PSNR 滤镜的 FFmpeg，逐一解码视频并复算指标。已用 FFmpeg 9.0 核对，解码器版本差异可能导致末位舍入不同。

## 在 GPU 上重跑

脚本对应原测量机器的 Linux / Grace Blackwell 环境。需要 4 张独占可见的 GPU（索引 0–3）、充足的主机内存、约 1 TB 模型权重及额外的缓存和输出空间。代码不包含模型权重、第三方 Python 环境归档或内部运行日志。

1. 准备 CUDA 13、uv、Git、`/opt/conda/envs/torch-base/bin/python`（PyTorch、huggingface_hub）和与机器匹配的 FFprobe。准备独立的 Python 3.12 SGLang 及 vLLM-Omni 环境，放在 `/tmp/vchrono/sg` 和 `/tmp/vchrono/vllm_omni`，或提供解压后带这两个目录的 `envs/sg-py312.tar` 和 `envs/om-py312.tar`。环境需有对应引擎依赖、NumPy、SoundFile、psutil、pynvml，以及生成拼图用的 Pillow、imageio 和 imageio-ffmpeg。
2. 在独立工作节点准备可写的 `/data/vchrono_magi2` 与 `/tmp/vchrono`。安装脚本会在这两处建环境、写入检查点与缓存。权重下载使用 [ckpt_manifest.json](results/ckpt_manifest.json) 中的修订号。`setup_envs` 是第一轮，`setup_envs_v2` 是补测轮，`setup_envs_cmp` 是夜市出片轮。每一轮使用对应的引擎检出目录，已有版本不符时安装脚本会停下提示。
3. 在仓库根目录为新结果指定单独的空目录，避免命中历史结果的跳过逻辑。下例运行夜市出片脚本。

```sh
export VCHRONO_ROOT="$PWD"
export VCHRONO_MAGI2_DIR="$(mktemp -d)"
export FFPROBE_BIN="$(command -v ffprobe)"
bash magi2/scripts/boot_compare.sh
```

[出片脚本](scripts/gen_visual_compare.py)会生成 vLLM-Omni 的临时 torchrun 入口，之后串行运行 5 组 SGLang 服务并生成 7 个候选样片，最后计算指标和拼接六宫格。结果保存在 `$VCHRONO_MAGI2_DIR/compare_videos`。

**标准样例**　准备好相应版本的引擎、检查点、Flash Attention 4 和 Sol-Attn 后，可用 [SGLang 脚本](scripts/bench_sglang_magi2.py)或 [vLLM-Omni 脚本](scripts/bench_vllm_omni_magi2.py)的 `--config-json` 参数指定单组配置。以下两例使用补测轮版本。

```sh
/tmp/vchrono/sg/bin/python magi2/scripts/bench_sglang_magi2.py \
  --config-json magi2/profiles/sg_4g_nvfp4_cost_sol.json

export PYTHONPATH=/data/vchrono_magi2/sol_attn_lse:/data/vchrono_magi2/repos/vllm-omni
export NCCL_ALGO='^NVLS' NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/tmp/vchrono/vllm_omni/bin/torchrun --standalone --nproc-per-node=4 \
  magi2/scripts/bench_vllm_omni_magi2.py --config-json magi2/profiles/om_4g_bf16_u4_r20.json
```

[boot_v2.sh](scripts/boot_v2.sh) 与两份 `run_*.py` 保留更广的实验队列，包括失败或未跑完的配置。部分配置可能耗尽显存或主机内存。优先使用单组配置核对结果。
