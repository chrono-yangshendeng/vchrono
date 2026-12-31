# Blackwell 兼容性记录

资源池名 B200-R；驱动报 `NVIDIA L20A`、计算能力 **10.0**、148 SM、183,359 MiB/卡（179.06 GiB）、上限 1,000 W，八卡两两 NV18。单节点 x86_64，256 逻辑核，2,161,669,349,376 字节主存。不是 SM103，也不是 132 SM 的 Hopper。时间戳以会话清单 UTC 为准，进程日志为 UTC+8。

运行时为 Python 3.12.13，PyTorch 2.15.0+cu132，Triton 3.9.0，Transformers 5.19.0，CUDA runtime 13.2、工具链 13.3.73，驱动 580.105.08，FA4 4.0.0b33，CUTLASS DSL 4.8.0，FlashInfer 0.7.8，qtorch 0.3.0，PyAV 19.1.0。BF16 来源共 78 个文件，1,024,511,329,018 字节，重新计算 SHA-256 与 B1 一致。上游转换器生成 41 个 DiT 与 11 个文本分片，合计 517,092,993,384 字节（不计 VAE 与辅助文件）；DiT 376 个、Qwen 400 个投影按通道量化。不是从另一个 FP8 仓库取的不同版本。

## 九次原版入口

下表中 `BF / FA / DS / SP / RB / RF / NV / RES` 使用 `torch.distributed.run --standalone --nproc_per_node=8 -m lightx2v.infer`，P02、5 秒、16:9、720p、25 fps、seed 42；`PG` 直接执行原版脚本，其犬与海滩提示、10 秒、16+4 步及预热保持不变。预设原文和路径见[上游配置](https://github.com/ModelTC/LightX2V/tree/70da275e613f3e8224a295db28e83d81a00c1e1b/configs/magi2)、[入口映射](experiment.py)，各文件 SHA 见对应会话。没有将失败时的用时或峰值列为成片性能。

| 入口（完整日志） | 实际第一处阻塞或回退 | 可以推断的范围 |
|---|---|---|
| [BF](logs/BF_1798726542680893466.log) · H100 BF16 FA3 | 仅第 0 层常驻。CPU `torch.empty(..., pin_memory=True)` → `cuMemHostAlloc` 物理内存分配失败，CUDA invalid argument | 加载即失败，不是 FA3 性能。此项与 CPU 权重量化有重叠，不能据此认定整机主存不足 |
| [RB](logs/RB_1798727052849413975.log) · 5090 BF16 | 0 层常驻、`pin_cpu_weights=false`，但 `pin_expert_down_blocks=16` 仍命中 `tensor.pin_memory()`，同一驱动错误 | 不能按全局开关推断所有权重均未锁页 |
| [RES](logs/RES_1798727157975318616.log) · 通用常驻 BF16 | 40 层加载成功，DiT 142.56 GiB/秩；预热明确 `Using the PyTorch reference attention instead of flash_attn3` | 记录警告 15 秒后主动收束，不是超时或 OOM；未跑完整片 |
| [NV](logs/NV_1798727385213478905.log) · 5090 NVFP4 | `dit quantization settings do not match`，实际权重索引为 `fp8-triton` | 初次 CLI 到不了注意力，不把格式不匹配当作内核不兼容的证据 |
| [RF](logs/RF_1798727400278924431.log) · 5090 FP8 | 同样先校验 `fp8-f16-accum` 与标准 FP8 索引 | 缩量程 FP8 的硬件约束另行实测 |
| [SP](logs/SP_1798727417484151281.log) · H100 FP8 Sparse | 25 层常驻，`MAGI-2 sage_attn2_sparse requires a 132-SM Hopper GPU and SP=8` | 显式拒绝，没有稠密回退 |
| [DS](logs/DS_1798727551123649879.log) · H100 FP8 Dense Sage2 | 组内协商失败，回退 `sage_attn2` 并关闭负载均衡；外部 SageAttention 2.2.0 抛出 `Unsupported CUDA architecture: sm100` | 回退库已编译 sm_100a，但 `sageattn` Python 分派无 sm100 |
| [FA](logs/FA_1798727778973502231.log) · H100 FP8 FA3 | 25 层常驻，预热回退 PyTorch 参考实现 | 和 RES 一样，观察到回退后主动收束 |
| [PG](logs/PG_1798727964057415743.log) · [渐进脚本](https://github.com/ModelTC/LightX2V/blob/70da275e613f3e8224a295db28e83d81a00c1e1b/scripts/magi2/run_magi2_t2av_8gpu_progressive.sh) | 同 DS，预热即遇外部库 `Unsupported CUDA architecture: sm100` | 尚未进入 540p → 720p 的正式生成，不能据此否定渐进算法 |

环境排错也保留：[第一次独立探针](logs/gates_1798727026422068871.log)报 `No module named 'cutlass'`，虚拟环境未自动处理已有依赖目录内的第二层 `.pth`；补注册 `nvidia_cutlass_dsl/dsl_packages` 后复测。DS 退出后下一次启动前，零占用检查曾读到各卡 1 MiB / 0%、无计算进程，控制器拒绝启动；复核登记和实机全部重新归零后才继续。后续启动和结束均要求连续两次归零。

## 为什么不能只改设备判断

1. **FA3**：运行时没有 `flash_attn_interface`，而且[原分派](https://github.com/ModelTC/LightX2V/blob/70da275e613f3e8224a295db28e83d81a00c1e1b/lightx2v/models/networks/magi2/kernels.py#L2588-L2610)还要求设备主版本为 9。无论模块是否存在，SM100 都不能由该分支得到 FA3。移植改为 FA4 并用 LSE 处理虚拟零值 sink。
2. **Sage2**：直接对未修改的 [Dense](logs/gluon-dense_1798727317326640018.log) 和 [Sparse](logs/gluon-sparse_1798727355845030251.log) 调用底层 launch，均在 SM100 触发 `LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.wgmma.commit_group.sync.aligned`，进程 SIGABRT。不是简单的 132 → 148 替换。移植保留上游 Q/K/V 预处理、保护与排序、分段校正和 Wave 通信，改为每 Q192 由三个 Q64 程序消费，`tl.dot` 做 INT8×INT8→INT32 和 E4M3×E4M3→FP32。Wave 按每 Q192 × 8 头共 24 CTA 和实机 SM 数重新计量；原始调度器的 8 ms 触发门槛、0.5 ms 改善下限和三轮校准不变。稀疏档不上 Wave。
3. **NVFP4**：[八秩实测](logs/gates_1798728120814592923.log)显示缩量程 FP8 检查要求 SM90/120；单独调用 `[N,8,128]` 注意力和打包 E2M1 专家，分别得到 `MAGI-2 NVFP4 attention requires SM120 and head_dim=128`、`MAGI-2 NVFP4 ranked experts require SM120`。注意力还显式调用 `nvfp4_attention_sm120_fwd`。这是该实现的限制，不是 B200 缺少 FP4 硬件。[5090 JSON](https://github.com/ModelTC/LightX2V/blob/70da275e613f3e8224a295db28e83d81a00c1e1b/configs/magi2/5090/magi2_5090_8gpu_sp8_ep8_nvfp4.json)指定 NVFP4 注意力、缩量程 FP8 线性层，单看文件名无法证明执行 NVFP4 专家。对比图的 NVFP4 条目来自 B1 的 vLLM-Omni，不是 LightX2V 成片。

## 数值与保护

[八秩数值检查](logs/port_1798728156947307062.log)使用 3,077 个有效 token，头维 128，GQA 8:1，非整块尾，显式 FP32 sink。相对 FP32 的最低余弦：FA4 0.999996、移植 Dense 0.999225、移植 Sparse 全保留 0.999225；按真实 80% 索引和校正构建掩码后的最低余弦 0.999311。独立强制把 rank 0 前 1,152 个查询行交给 rank 1 再传回，所有秩最大绝对差均为 0。强制迁移仅验证数据路径，不计入自动校准的收益。

[选择器记录](tests/port_1798728156947307062.0.json)表明，“保护”并非无条件保留全部非视频块。在 `[18200,431,647,1800,5200]`（视频、音频、文本、两段参考）下，95% 仅留 11/206 块，音频 4/4、文本 6/6 均覆盖，参考分别保证 1/15、2/42，跨界块会重计。在 `[3600,420,610,200]` 的预算压力测试中，95% 只留 2/38 块，音频 0/4、文本 1/6。每个保证块都被选到也不代表全部音文受保护。生成时对每一层每个实际索引表验证升序、尾块及保护命中，见逐秩 `masks` 和 `lengths`。首帧 I2AV 归入视频条件，不虚构额外参考段。
