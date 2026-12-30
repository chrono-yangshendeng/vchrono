<img src="assets/icon.svg" width="64" height="64" alt="">

# vchrono

视频生成模型推理性能调研、稀疏注意力评测与算子级优化研究仓库。

- **[MAGI-2 视频生成实测与双屏对比](https://chrono-yangshendeng.github.io/vchrono/magi2/)** — 4 × NVIDIA GB200，8 条同场景样片、耗时与显存曲线、画质和音频相似度。
- **在线计算器与 56 组真机实测曲线（GitHub Pages）**：[https://chrono-yangshendeng.github.io/vchrono/](https://chrono-yangshendeng.github.io/vchrono/)
- **在线交互图文版 Survey**：[https://chrono-yangshendeng.github.io/vchrono/minimax-h3/survey/](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/survey/)
- **在线 Archify 架构图**：[整体架构图](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/diagrams/minimax-h3.html) · [单层算子瓶颈图](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/diagrams/h3-operators.html)

## 研究专题

- **[MAGI-2](magi2/)** — [基准脚本](magi2/scripts/) · [35 条基准记录](magi2/results/) · [8 条原片、六宫格与指标](magi2/compare_videos/) · [在线报告](https://chrono-yangshendeng.github.io/vchrono/magi2/)

- **[`minimax-h3/`](minimax-h3/README.md)** — MiniMax H3（33B Dense 音视频 DiT）架构剖析、公开推理性能调研（SGLang / vLLM-Omni / InferenceX）、训练免微调与后训练稀疏注意力综述、交互式架构图及算子优化数值原型。
  - OpenAI 风格交互式显存与性能计算器：[`minimax-h3/calculator/index.html`](minimax-h3/calculator/index.html)
  - Baseline 锁版清单与矩阵校验器：[`minimax-h3/configs/baselines.yaml`](minimax-h3/configs/baselines.yaml) · [`minimax-h3/configs/checkpoints.yaml`](minimax-h3/configs/checkpoints.yaml) · [`minimax-h3/configs/validate_matrix.py`](minimax-h3/configs/validate_matrix.py)
  - 多卡 Serving 计划与排列组合配置矩阵：[`minimax-h3/docs/serving-benchmark-plan.md`](minimax-h3/docs/serving-benchmark-plan.md)
  - 交互图文版 Survey：[`minimax-h3/survey/index.html`](minimax-h3/survey/index.html)

## 已接入的 Baseline 与 SOTA 源码 Submodules（`third_party/`）

```bash
git clone --recurse-submodules --shallow-submodules https://github.com/chrono-yangshendeng/vchrono.git
```

| 路径 | 上游仓库 | 分支 | 定位 |
| --- | --- | --- | --- |
| `third_party/sglang` | [`sgl-project/sglang`](https://github.com/sgl-project/sglang) | `main` | 官方 Baseline 1（SGLang Diffusion） |
| `third_party/vllm-omni` | [`vllm-project/vllm-omni`](https://github.com/vllm-project/vllm-omni) | `main` | 官方 Baseline 2（vLLM-Omni） |
| `third_party/InferenceX` | [`SemiAnalysisAI/InferenceX`](https://github.com/SemiAnalysisAI/InferenceX) | `main` | 统一评测契约与 `h3-v2.yaml` Prompt 集 |
| `third_party/MiniMax-H3` | [`MiniMax-AI/MiniMax-H3`](https://github.com/MiniMax-AI/MiniMax-H3) | `main` | 官方原版模型配置与参考契约 |
| `third_party/FastVideo` | [`hao-ai-lab/FastVideo`](https://github.com/hao-ai-lab/FastVideo) | `main` | FastH3 全家桶与 `tcgen05`/Triton VSA 源码 |
| `third_party/vdn-minimax-h3` | [`OpenVDN/vdn-minimax-h3`](https://github.com/OpenVDN/vdn-minimax-h3) | `main` | VDN-H3 50 步与 8 步混合注意力参考实现 |
| `third_party/Spark-H3` | [`zechengtang/Spark-H3`](https://github.com/zechengtang/Spark-H3) | `main` | Spark-H3 Training-Free 稀疏注意力（SM90/SM120） |
| `third_party/Sana-sol-engine` | [`NVlabs/Sana`](https://github.com/NVlabs/Sana/tree/sol-engine) | `sol-engine` | Sol-Attn 内核依赖与 NVIDIA Sol-Engine 基线 |
  - 架构与算子数学优化文档：[`minimax-h3/docs/architecture-and-operator-analysis.md`](minimax-h3/docs/architecture-and-operator-analysis.md)
  - Archify 交互式架构图：[`minimax-h3/diagrams/minimax-h3.html`](minimax-h3/diagrams/minimax-h3.html) · [`minimax-h3/diagrams/h3-operators.html`](minimax-h3/diagrams/h3-operators.html)
  - 阶段性调研报告与实验计划：[`minimax-h3/reports/`](minimax-h3/reports/)
  - 算子优化 NumPy 验证：[`minimax-h3/experiments/h3_route_checks.py`](minimax-h3/experiments/h3_route_checks.py)
