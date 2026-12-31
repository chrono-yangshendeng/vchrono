# 复杂运镜与音画评测 · MAGI-2 / MiniMax H3

[下载单文件离线报告](https://raw.githubusercontent.com/chrono-yangshendeng/vchrono/main/magi2/eval_complex_h3/index.html)，另存为 `index.html`，用浏览器打开。GitHub 代码预览不会运行 HTML。内嵌 80 段 H.264/AAC 预览、提示词、首帧、配置、逐片 JSON 与 CSV；曲线、左右同步、切音、慢放、事件跳转与随机遮标投票均可断网使用。历史出处和高清四宫格等外链需要联网；切换「本地原片」需要有 `native/` 的完整本地目录。

[结果与判读](results.md) · [场景](prompts/README.md) · [总表](measurements.csv) · [参数与请求矩阵](config.json) · [环境锁](raw/environment.json) · [原始记录](raw/) · [质量与运动轨迹](scores/) · [图表](charts/) · [遮标结果](ratings.json) · [复核统计](summary.json) · [同引擎直接消融](diagnostics.json)

同一条 10 秒穿窗追骑，4 卡 BF16：MAGI-2 277.30 秒，H3 81.14 秒。开各自的主加速档后为 133.42 和 24.73 秒。H3 速度领先，但在 10 秒片里偏平飞，MAGI-2 的下俯和升高更明显。**看 5 秒版本，胜负会反过来。**

**交付核对：** 126 条原生双流（123 条固定请求和 3 条补充复测）、24,472 帧、148,798 个 NVML 采样时刻。116 条 720 档有统一播放母版；另有 9 条 768 档画布对照、1 条低帧率预览。[采样统计](summary.json)保留间隔超限次数和最坏间隔，不补值。公开版的 4 条四宫格各含 4 条音轨，本地和共享存储共保留 16 条四宫格。

| 10 秒四宫格 · 1920×1080 | 建议检查的时间 |
|---|---|
| [P02 穿窗追骑](grids/P02_10s.mp4) | 4.5 秒窗台下俯，7.5 秒轮子，末段有没有升高 |
| [P05 水火碎片](grids/P05_10s.mp4) | 4 秒杯脚受力，5.6–7.5 秒烟与明火 |
| [P10 双人中文](grids/P10_10s.mp4) | 0–2 秒首句，4.8–5 秒镜头是否对准说话人，7.2 秒手掌和鼓 |
| [P11 热气球](grids/P11_10s.mp4) | 1.2 秒第一次点火，4.8 秒吊篮转向，8.2 秒第二次点火 |

上排是 MAGI-2 BF16、Mixed D3 S5，下排是 H3 BF16、SubBlock + Cache-DiT。按此顺序可选 4 条音轨；只支持默认音轨的播放器会播放左上角。要随画面切音或查看 W4A4，请用离线 HTML。

**初评与复核分开。** [分帧放大](sheets/recheck.png)后，P09 Mixed 的钥匙仍可见，P10 的 H3 角色也没有面部融合。保留遮标时写下的原话和分数，不把这两条初印象当事实。[勘误](findings.json)与[剔除争议场景的敏感性分析](summary.json)同步放在离线页中。「退化边界」可看 10/15 秒消融图；有完整原片时，「同步看样」还可切换全部 720 档实测版本。

## 读数规则

- **测试单位是请求，不是帧。** 性能主样例 P02 穿窗追骑，固定 seed 42，各配置、时长各一次，不报 P50/P95，不把帧当独立的统计样本。5 秒主面板 12 场景 × 5 档，10 秒深测 P02、P05、P10、P11 × 5 档。性能与画质共用的请求只跑一次。额外比较 P02/P10 的时长和单变量消融，详见 [预先固定的 123 条矩阵](https://github.com/chrono-yangshendeng/vchrono/blob/957cc32d1e12cf2deca37c76d48ed15e72cc4af0/magi2/eval_complex_h3/config.json)。
- **原生规格与展示分开。** MAGI-2 Base 1280×720 @ 25、44.1 kHz 立体声；预览档名为 540p，原生 896×512 @ 12.5。H3 FL2VA 使用 `short_edge=720`、16:9（I2V 为 auto），引擎按 32 像素网格解析至 1280×704，固定 24 fps / 32 kHz 立体声。另测 768 短边对照历史。保留 `ffprobe` 的实际尺寸、帧数和流时长。两模型的 I2V 输入是同一文件而非各自生成的近似图。
- **核对码流，不把同名参数当作等效。** 正式轮每条都读 x264 SEI，Omni 直接指定 CRF 18，SGLang 用质量值 `output_compression=64` 得到 CRF 18。B 帧分别 0 / 3，不能消除所有编码差异。“无损”指未量化、未稀疏、无跳步的 BF16 配方，不指 H.264 无损。见 [CRF 41 预实验隔离与重跑说明](pilot_notes.md)。预实验不参与主表、排名与统计。
- **一条耗时含生成与封装。** Omni 为进程内同步模型调用至本地 H.264/AAC 封装结束，另给管线时间；SGLang 为本机 HTTP POST 至轮询发现 MP4 完成（约 100 ms 轮询，含排队与封装）。不含冷启、预热、下载、归档、评分或展示转码。不同引擎的编解码和前端仍有差异。H3 49 更新与 MAGI-2 16 步是各自使用的推理配方，不是等 FLOPs。
- **分母明确。** 吞吐 = 解码验证的原生帧数 / 耗时；每卡吞吐再除活跃 GPU 数。成本 = `单价 × GPU 数 × 耗时秒 / (60 × 请求片长秒)`；默认示例价 5 USD/GPU·h，可在 HTML 修改。按有效分配的卡折算，非整节点预留账单。功耗是各活跃卡每个定时样本的算术平均，不是整机墙插功耗。显存是计时段单卡最大 NVML used。原始 `csv.gz` 为单调时钟相对秒数、各卡 MiB/mW/利用率；保留平均及最大间隔，**目标** 100 ms 不保证严格等间隔。加载和预热见 `raw/init_*`。
- **历史基线不补点。** [MAGI-2 标准样例](../summary_measured.json)用成功 JSON，Omni 优先取 `e2e_with_mp4_s`；[夜市 BF16](../compare_videos/01_lossless_bf16_vllm_r20.json) 不含封装，单列。历史 [H3 gb200_e](../../minimax-h3/benchmarks/gb200_e.md) 用同类 SGLang、DP1/C1、1344×768、三条请求均值和 `timed_vram_gib`；8 卡仅 5 秒。历史 1/2 卡亦只有 5 秒，不拼接出 10/15 秒数据。公开 [SGLang](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2) 与 [vLLM-Omni](https://vllm.ai/blog/2026-12-29-magi2-day0) 为离线、不含封装、PyTorch 分配峰值，无功耗；详见 [external.json](external.json)。外部价格只乘各自实报时间。

## 配置

本轮 4 × GB200（每卡 189471 MiB，sm_100），单节点、DP/TP/Ring/批量/并发均为 1。实际启动参数以 [config.json](config.json) 的 `launches`、[experiment.py](experiment.py) 的 `payload()` 和 [omni.py](omni.py) 为准。环境变量和模型路径均用占位符，`$RUN` 是本目录，`$LOCAL` 是本地 NVMe，`$H3` 是 H3 权重根，`$SG` 和 `$OM` 是两个独立 Python 环境。

| 档 | 执行路径 | 权重、并行、驻留 |
|---|---|---|
| M | Omni `Magi2VideoPipeline`，BF16 Dense | U4=EP4，TE TP4，VAE patch 4，copy_engine；rank-local mmap DLO、no allgather、保留并条带排列 20/40 层；按需搬运 TE 和音视频编解码器 |
| MF | SGLang FA4，FP8 experts fast | U4=EP4，DiT 40/40，TE 逐层，其余组件按需卸载；不开缓存 |
| MD2 / MD3 / MD4 | SGLang `nvfp4_cost`，Sol τ=1.0 | 同上，首 2/3/4 步稠密 + S5。MD3S4、MD3S6 只改缓存；短序列可能走引擎稠密回退，配置名不证明逐层命中 |
| MW / MN / MS | SGLang FA | W4A4 + S5 / Mixed 无缓存 / Mixed + S5；比较 MW 和 MS 才固定了注意力及缓存 |
| H1 / H2 / H4 | SGLang H3 BF16 Dense | U1/2/4，FL2VA，50 层，TE / VAE 常驻，在线 AdaLN，flow shift 12 / 3；无 EP |
| HS / HF | SGLang H3 U4 | HS 为 BF16 + SubBlock 0.75，前 10 步不稀疏，Cache-DiT F1/B0/W4/RDT 0.12/MC2；HF 为 MXFP8 Dense |

**主机内存约束：** 不在 957 GiB、无 swap 的主机上打开 SGLang BF16 多卡 CPU 锁页卸载。SGLang 这里明确使用 `--pin-cpu-memory false`；Omni 条带式 rank-local 路径的内部固定内存是另一种实现。各组通过同一排他锁串行运行，只清理本进程创建的会话，切换前后要求四卡均无进程、显存和利用率为零。

FA 命令参数为 `fa`，在本轮 Blackwell 上由[固定版本的 CUDA 后端](https://github.com/sgl-project/sglang/blob/4775d5672993396156efed5e87f1d007e8715b3a/python/sglang/multimodal_gen/runtime/platforms/cuda.py#L812-L833)选择 FA4。Omni 的 `rank_local_mmap` 是[后端路径](https://github.com/vllm-project/vllm-omni/blob/1588450c5eb89ad5d6827d4c22f6a9ae36e339a9/vllm_omni/diffusion/offloader/distributed_layerwise_backend.py#L2366)，不是另一个同名启动参数。Sol 接口按 [bootstrap.sh](bootstrap.sh) 修正返回值为 `(output, lse)` 并校验哈希。参阅[日志摘录](raw/engine_evidence.json)：日志标记可能包含预热或每个进程只打印一次，不是逐算子 trace。

## 复现与校验

准备干净且已预约的同型节点，检查登记和 `nvidia-smi`。共享根包含检出的本仓库、`models/MiniMax-H3`、`envs/sg-py312.tar`、`envs/om-py312.tar`、`envs/ffprobe`；环境包、模型与内部日志不随仓库发布。首次恢复脚本使用 `uv`、Git 与可运行 Hugging Face Hub 的 `HF_PYTHON`，锁定 `../revisions.json` 的 `setup_envs_cmp` 和 `../results/ckpt_manifest.json`，只用本节点 NVMe。完整重跑应使用**新的共享输出目录**，不要将已发布的 `raw/`、`scores/`、`clips/` 等当成本次输出。仅同一实验中断续跑时才复用已校验条目。

```bash
set -eu
src="$VCHRONO_ROOT/magi2/eval_complex_h3"
EVAL_ROOT=$(mktemp -d "$VCHRONO_ROOT/magi2/complex-run.XXXXXXXX")
export EVAL_ROOT
cp -R "$src"/*.py "$src/bootstrap.sh" "$src/gate.json" "$src/prompts" "$EVAL_ROOT/"
cd "$EVAL_ROOT"
bash bootstrap.sh
PY=/tmp/vchrono/sg/bin/python
"$PY" prompts/suite.py
"$PY" experiment.py
mkdir -p raw
"$PY" capture.py
"$PY" -u run.py --continue-groups M H4 HS MD3 MW HF H1 H2 MF MD2 MD4 MN
"$PY" -u geometry.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" postprocess.py
CUDA_VISIBLE_DEVICES='' "$PY" delivery.py
CUDA_VISIBLE_DEVICES='' "$PY" details.py
"$PY" log_evidence.py
```

`run.py H4 --only H4_P02_5s_720` 可复现单条（每次启动仍先单独预热）。`geometry.py` 增加 [三条同画布检查](raw/controls.json)。长任务在节点内以独立会话运行并将 stdout/stderr 写共享日志。`postprocess.py --follow` 和 `delivery.py --follow` 在持锁期间增量处理已完成的 MP4；二者只用 CPU。每组结束检查进程和空闲状态，整批 GPU 工作完成即释放；后续制图与分析不占用实验卡。重做本地分析时，把新目录中的原始产物放入本仓库的**单独副本**对应目录，保留上级历史数据相对位置；不可复用发布版评分或解盲对应表。

原片 `native/<id>.mp4`、`raw/<id>.json`、压缩采样、`scores/<id>.json` 用同一 ID 和 SHA-256 对应。完整原生库、按时间戳统一至 1280×720 / 25 fps / 44.1 kHz 的播放母版 `masters/`、全部四宫格 `grids/` 和高清接触表 `sheets/` 保留在共享存储与实验本地。Git 收录内嵌预览、四个 10 秒四宫格和精选高清接触表；原片清单、哈希、大小及交付核验分别在 [测量清单](measurements.csv)、[母版记录](raw/delivery.json)、[预览清单](previews.json)。预览从原片另行编码至 640×360，不用于任何客观比较或遮标打分。

本地使用 Python 3.12、NumPy 2.3.5、SciPy 1.18.1、Pillow 13、`opencv-python-headless` 5.1、PyAV 19.1、`imageio-ffmpeg` 0.8.2、Matplotlib 3.11（中文字体）、`faster-whisper` 1.2.1。若重做分析：在新目录按随机顺序检查 `review/*.png`、`details/*.png`，先冻结新 `masked.json`，再 `python rate.py`；具备原片时运行 `python speech.py`、在独立的 `mediapipe==0.10.32` 环境运行 `python landmarks.py`，最后执行 `python data.py`、`python diagnostics.py` 和 `python portable.py`。新生成的密钥与旧评语不能混用。`findings.json` 与 `results.md` 是对本轮材料的判读，不应复制给重跑结果。

从 Git 检出后可直接重建、验证发布版，不需要 GPU、权重或私有素材。重建播放预览时会复用 `index.html` 内由哈希固定的字节。

```bash
python build.py
python charts.py
python verify.py
python test_web.py
```

`test_web.py` 额外需要 Playwright 与支持 H.264/AAC 的浏览器。`verify.py --corpus` 还核对未提交的原片哈希、码流参数、母版与所有四宫格。`speech.py` 在原片上离线识别英/中文，首次下载固定的 Whisper small 权重。`rate.py` 在冻结遮标记录之后以 `review/*.json` 解码排序，主样本和长片分别计数。浏览器里的五维投票是另一次本地评审，不会改变报告数据。

## 质量指标不能回答什么

1. 同模型、同提示词、同种子、同尺寸比较 FFmpeg 全帧 YUV PSNR / SSIM，以及共同长度的立体声 PCM、40 ms Hann 窗 / 10 ms 步距 STFT 幅度余弦与信噪比。不平移波形。低分可能只是换了构图或相位；MAGI-2 BF16 与加速档跨引擎。异规格预览单列。原环境无 LPIPS，另报频谱与帧差。
2. Farnebäck 光流用 384×216 灰度帧对，按原生 fps 与 1280 像素宽度换算 px/s。另以稀疏角点和 RANSAC 仿射一致运动量辅助辨别。光流不是轨迹真值；物体、闪烁与雨水均会增大光流。清晰度为 640×360 拉普拉斯方差中位数。闪烁代理为运动补偿后平均亮度差超过 10/255 的帧对比例，遮挡也会触发。I2V 首帧 SSIM 独立对输入图。
3. 起音从对数频谱正向通量取显著峰，视觉候选取帧差变化峰；分别在目标 ±250 ms 内取最近未用峰，无峰留空。不是语义事件检测或唇形鉴定。ASR 仅给语言，不给台词，标点与大小写归一化后的字符错误率也受识别误差影响。
4. [评价规则](prompts/README.md)只把遮标关键帧的可见信息纳入单评审胜负；它不等于多人双盲、真人听辨或对全部连续帧的判断。[门槛](gate.json)是预设的人工复核触发器，不是生产质量合格证。对画面漂移、台词错配、真实同步问题保留单独否决权。
5. [语音活动](speech.json)用 Silero VAD，100 ms 最短语音、150 ms 最短静音、不补边；另用 200 ms 补边重识别以检查 ASR 漏字。[脸高与口部开度](landmarks.json)是事后核查：仅双脸可见且鼻尖相隔超过 15% 画宽时比较左右开度；遮挡、转头或检测失败保留空值。目标轮次错位、检测到语音与嘴形是否同步是三个不同的问题。
6. [补充诊断](diagnostics.py)固定同一 SGLang 引擎，直接比较 P02/P10 每个只改一项的配对。音频取 P08 各拍后 20–380 ms 的 Hann 窗，报告 160–900 Hz 最强谱峰而非基频。最长近静止段使用相邻灰度帧平均绝对差小于 1/255 的连续区间，不把静态构图说成播放卡顿。这些事后诊断不更改原始评分。
