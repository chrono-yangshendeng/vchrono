# MAGI-2 · LightX2V / SM100

[离线交互报告](index.html) · [实测结论](results.md) · [原版审计](audit.md) · [数据和样片索引](appendix.md) · [逐请求](measurements.csv) · [历史对照](history.csv) · [配对提速](effects.csv) · [逐片质量](quality.csv) · [同权重质量](controls.csv) · [逐帧观察](observations.json)

**阶段结果，未完成全矩阵。** 8 卡实测为 BF16 FA4、FP8 Dense Sage2 与 80/90/95% Sparse 的 SM100 移植版，111 次正式请求，另有 5 次预热。原实例在 Dense P11 10 秒期间结束，[最后一次会话](interruption.json)没有退出码或事后 GPU 读数。未取得 LightX2V 四卡数据，[4→8 表](scaling.csv)仅含列头。FP8 FA4、自动 Wave、选择器全保留、渐进版和 20/30 秒也没有可用的实测成片。NVFP4 原生入口与硬件探针见审计。

下载 `index.html` 后本地打开。曲线、147 个预览、质量表和配置不依赖服务器；高清 [PNG](sheets/) 与 [46 个四路 AAC 的 MP4](grids/) 需同时下载同名目录。音轨 1–4 分别对应左上、右上、左下、右下。全部是生成视频，含实拍风格文生片和两条原创首帧条件片。预览和对比片均不用于打分。逐帧检查见[相邻帧诊断](diagnostics.md)。

无需 GPU 或原片即可校验本归档。在本目录、装有 PyAV 与 Pillow 的 Python 3.12 环境运行 `python verify.py`；`python test_web.py` 另需 Playwright 和带 H.264 / AAC 的 Chromium，可用 `BROWSER` 指向浏览器。`python build.py` 可从已有 HTML 中读取哈希校验通过的预览重新打包。完整原生视频与单独预览不重复提交；重算感知指标需原生视频。

## 三类证据不可混写

- [未改版](logs/)：加载官方 JSON 或直接调用 progressive 脚本。**不**更改架构判断、编译、warmup、解码器或驻留数。识别到显式的 PyTorch 参考注意力警告后，控制器再观察 15 秒并终止本次子进程组；这叫已观测回退，不叫视频完成。错误保留完整堆栈，移除机器与路径标识。见 [会话清单](runs/) 和 [100 ms 目标采样](traces/)。
- [算子探针](tests/)：真实 8 秩 NCCL、每秩独立随机输入。分别检查 FA3、Sage2 协商与回退、稀疏守卫、缩小动态范围的 FP8、NVFP4 注意力与专家。再直接调用 Hopper 消费内核检查编译性，未篡改 `torch.cuda.get_device_capability`。探针不是端到端跑分。
- [SM100 移植](port.py)：在独立目录中生成，不能称为官方 B200 性能。原来的 `flash_attn3` 分派点在移植树内接到 FA4，按 LSE 乘 `sigmoid(lse−sink)`。从实际调用计数核对后端，不靠 JSON 名字判断。保留上游采样、Qwen、EP、RoPE、VAE、INT8 QK / FP8 PV、Smooth-K、块选择与质量校正路径，注意力的 Hopper WGMMA 消费阶段替换为 [SM100 Triton](sm100.py)。SP4 时每秩串行处理两个独立 8:1 GQA 组。

## 版本与复现

代码锁定 [LightX2V 70da275e](https://github.com/ModelTC/LightX2V/tree/70da275e613f3e8224a295db28e83d81a00c1e1b)，回退库 [SageAttention eed55afe](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5)。[机器与实际版本](machine.json) / [源权重校验](bf16.json) / [转换分片](fp8.json) / [生效参数及变更前后哈希](config/)。输入来自[原始 36 组双格式文本](../eval_complex_h3/prompts/manifest.json)、P11 与 P12 PNG，以及[雨夜夜市](../scripts/vivid_prompt.txt)。程序对去除首尾空白的文本复核 SHA-256，不改写提示。

| 组件 | 权重 revision |
|---|---|
| sand-ai/MAGI-2 | `b2622a9d6c127c66ca73d28a73fdd7050f9e171c` |
| Qwen/Qwen3.5-27B | `81a287ca484a5e71148f5beb7f367bb5286d70f9` |
| sand-ai/MAGI-2-TurboVAED | `e71461270f40d2d3f0105961213ba959e06d668b` |
| Wan-AI/Wan2.2-TI2V-5B | `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` |
| earlab/EAR_VAE | `5950873f1bca6d105fb873af8b68f43b05380093` |

在本目录工作。准备 Python 3.12 + CUDA 13、可用的 PyTorch/Triton、FFmpeg/ffprobe、`nvidia-ml-py` 和 `psutil`，参照 `machine.json` 锁定运行时。`WORK` 是独立的本地高速盘，`OUT` 是本实验独占的新持久化目录，均需绝对路径。`BF16` 指向上游的 5 组件布局（`base/text_encoder/turbo_vae/vae/ear_vae` 是并列目录）。磁盘为两套权重预留至少 1.6 TB。共用只读权重即可，不要求重新下载。例：

```bash
export WORK=/path/to/scratch OUT=/path/to/persistent BF16=/path/to/MAGI-2
export FP8="$WORK/fp8" INPUTS="$WORK/inputs" LIGHTX="$WORK/light"
mkdir -p "$OUT" "$INPUTS"
cp ../eval_complex_h3/prompts/{*.magi.md,P11.png,P12.png,manifest.json} ../scripts/vivid_prompt.txt ../eval_rba_sparse/checksums.json "$INPUTS/"
gh repo clone ModelTC/LightX2V "$LIGHTX"
git -C "$LIGHTX" switch --detach 70da275e613f3e8224a295db28e83d81a00c1e1b
gh repo clone thu-ml/SageAttention "$WORK/sage"
git -C "$WORK/sage" switch --detach eed55afe8c3213a2e32a7d6aec150fd79d6e49f5
export PYTHONPATH="$LIGHTX:$PWD:$WORK/sage"
export TRITON_CACHE_DIR="$WORK/triton" TORCHINDUCTOR_CACHE_DIR="$WORK/torchinductor"
export TORCH_EXTENSIONS_DIR="$WORK/qtext"
```

SageAttention 2.2.0 的 `setup.py` 需要在两组编译参数中使用 `c++20` 替代 `c++17` 以满足 PyTorch 2.15 的头文件，分派逻辑不变。仅用于回退验证。实际依赖环境是在已有同机运行时之上做的隔离安装，CUTLASS 的 `dsl_packages` 必须在搜索路径内。先检查 `from flash_attn.cute import flash_attn_func`。`convert_cpu.py` 仍用原仓 qtorch、按最后一维逐通道量化，分片并行，不是重新训练；断点恢复需原文件时间戳、标记及分片头校验都通过。

```bash
(cd "$WORK/sage" && CUDA_VISIBLE_DEVICES='' TORCH_CUDA_ARCH_LIST=10.0 MAX_JOBS=10 NVCC_THREADS=2 python setup.py build_ext --inplace)
python - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from experiment import BF16, INPUTS, OUT, digest, save
import json
lock = json.loads((INPUTS / "checksums.json").read_text())
def check(k):
    p = BF16 / k
    assert [p.stat().st_size, digest(p)] == lock[k], k
with ThreadPoolExecutor(12) as pool:
    list(pool.map(check, lock))
save(OUT / "bf16.json", lock)
PY
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python convert_cpu.py --workers 16
```

### 上卡与执行

仅在已获授权的专用窗口执行。共享节点必须先登记、等待并复读、实测 8 卡零占用和无计算进程。`B2_RESERVED` 是对外部前置步骤的声明，不会替你登记。所有进程完全退出后核验并立即释放。各组用独立进程，不允许与其它作业重叠。

```bash
export B2_RESERVED=0,1,2,3,4,5,6,7
python supervise.py --stock BF RB RES --timeout 1200
python supervise.py --probe gluon-dense gluon-sparse --timeout 260
python supervise.py --stock NV RF SP DS FA PG --timeout 1200
python supervise.py --probe gates --timeout 360
python port.py
export LIGHTX="$WORK/sm100"
python supervise.py --probe port --timeout 600
```

核对八份移植探针的数值及退出码后再跑主测。`Z` 是走完整选块路径的 0%，`T` 是不走选块的 Dense；`W` 只在 Dense 上打开 Wave。`G` 是 540p、25 fps 的 16 步草稿，再解码、双线性放大、Wan 重编码与 720p 的第 13–16 步重去噪。不能用单阶段 540p（原片 896×512）、12.5 fps 当同质基线。稀疏率是目标丢块率，每个 Q192 的预算 `NK - floor(NK × sparsity)`，KV128。末块、文本、音频、参考锚点按上游预算排列；首帧条件与独立参考块不同。每层检查实际索引是否严格递增、末尾是否保留、保证块是否全部命中。

```bash
# 已实测的顺序；T 的 P11 10 秒后缺测
python supervise.py --groups B S80 S90 S95 T
```

以下是**待补实验**的入口，不代表已运行。新窗口需重新登记、复读、核验空闲，另存运行配置并重新核对环境与权重。20/30 秒先做容量确认，不要据 15 秒显存外推。

```bash
python supervise.py --groups T --select P11_10s_720 WOK_10s_720 P02_15s_720
python supervise.py --groups F W Z G
python supervise.py --groups S95 --select ref
python supervise.py --cards 4 --groups F T S80 S90 S95
python supervise.py --groups S95 --extra --select P02_20s_720
python supervise.py --groups S95 --extra --select P02_30s_720
```

这是整组入口，具体执行顺序和例外以 [实际会话](runs/) 和 [有效配置](config/) 为准。单一形状用 `--select P02_10s_720`。同一 `OUT` 下已完成记录需校验原片才跳过；若首条已完成但复测不在同一进程，先以完整步数再做一次形状启动，记录为 `prime`。未成功的请求不进 CSV。

### 度量与回传

`worker.py` 从同步 `run_request` 前到本地 H.264 / AAC 封装完成；`prepare_request` 在计时窗外，编码端包括请求内首个去噪阶段前的工作，去噪逐步同步，渐进模式的中间阶段单列，封装含尾部屏障。启动和预热另记。`ffprobe -count_frames` 核对双流、帧数、尺寸、帧率、采样率、声道和时长，并检查 x264 的 CRF。每条写回原片及 [逐请求 JSON](raw/)；控制器 100 ms 目标周期采集全进程组，每卡 MiB、mW、利用率以及进程树 RSS，使用同机单调时钟裁出计时窗。RSS 可能重复计入映射页，峰值含缓存，不等于活跃张量。价格统一情景价 5 USD/GPU·h，非采购报价。

```bash
python snapshot.py run01 --native
# 按授权通道取回单个 run01.tar，设置 SNAPSHOT_SHA256 为上行打印的摘要；以下在本地
python ingest.py /path/to/run01.tar "$SNAPSHOT_SHA256"
python score.py h3 magi speech
python contrast.py
python lips.py
python records.py
python charts.py
python render.py
python details.py
python tables.py
python build.py
python verify.py --native
python test_web.py
```

`snapshot.py` 只导出已正常收尾的会话。本次中断的 T 例外：单独回传已写完的结果、原始采样前缀与日志；[恢复检查](recover.py)验证完整行、时间戳、落盘清单和校验和，不补写 gzip 尾或模拟空闲。`verify.py` 完整模式检查本次固定快照；新增实测时先用 `--partial` 检查逐请求一致性，更新覆盖断言后再做全量检验。

本地评分需原始 `native/`（含 B1、A1 的原片），不能拿预览复算。使用与 B1 相同的 CPU 环境：Python 3.12、Torch 2.11 / torchvision 0.26、LPIPS 0.1.4、OpenCV 5.1、PyAV 19、NumPy、SciPy、Pillow、imageio-ffmpeg、Matplotlib、faster-whisper；MediaPipe 0.10.32 独立环境。对全帧原生 YUV 算 FFmpeg PSNR/SSIM，逐帧原生 RGB 算 LPIPS Alex v0.1；音频取共同立体声 PCM，44.1 kHz、40 ms Hann、10 ms 步长的幅谱余弦；光流和闪烁复用 [A1 定义](../eval_complex_h3/metrics.py)。不做最优时间平移。ASR 无文本提示，双脸同时可见才记左右开度；两项不能证明口型同步。B1 原片仅有共同 8 条 5 秒及 P02、P05、P10、夜市 10 秒；不同模型不共享噪声，H3 只与自己的原生 BF16 算参考距离。
