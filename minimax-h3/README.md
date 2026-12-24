# MiniMax H3 架构、推理性能与稀疏注意力调研

> **在线交互页面（GitHub Pages）**：
> - [显存计算器 & 56 组真机实测曲线（GB200 / H20 96G / RTX PRO 6000）](https://chrono-yangshendeng.github.io/vchrono/)
> - [交互图文版 Survey《MiniMax H3 快了 14 倍，多少功劳属于稀疏注意力？》](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/survey/)
> - [Archify 模型整体架构图](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/diagrams/minimax-h3.html) · [单层算子与计算瓶颈图](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/diagrams/h3-operators.html) · [单算子加速估算器](https://chrono-yangshendeng.github.io/vchrono/minimax-h3/diagrams/h3-latency-explorer.html)

本目录收录了围绕 **MiniMax H3（33B Dense 音视频联合生成 DiT）** 的架构剖析、多卡真机实测、公开调研、实验计划、交互式架构图与算子优化原型代码。

---

## 目录导航

| 模块 | 文件 | 说明 |
| --- | --- | --- |
| **第 2 步多卡实测结果** | [`benchmarks/gb200_e.md`](benchmarks/gb200_e.md) · [`results/gb200_e/`](benchmarks/results/gb200_e/)<br>[`benchmarks/h20_96g.md`](benchmarks/h20_96g.md) · [`results/h20_96g/`](benchmarks/results/h20_96g/)<br>[`benchmarks/pro6000.md`](benchmarks/pro6000.md) · [`results/gala2_pro6000/`](benchmarks/results/gala2_pro6000/) | **56 组跨三代架构实测**（`GB200-E` 34 组 + `H20 96G` 18 组 + `RTX PRO 6000` 4 组零干扰），全部经脱敏审计并合入计算器校准集（总计 90 条校准记录） |
| **OpenAI 风格显存与吞吐计算器** | [`calculator/index.html`](calculator/index.html)<br>[`calculator/h3_model.js`](calculator/h3_model.js)<br>[`calculator/calibration_data.json`](calculator/calibration_data.json) | 支持 H800 / H20(96G & 141G) / RTX PRO 6000 / B200 / **GB200** / B300 × NVLink / 400Gbps RDMA × 算法/蒸馏/并行/Offload 组合，内置 3 类核心显存/吞吐曲线、多配置 Pin 对比与 Step 2 实测校准叠加 |
| **Baseline 配置文件与矩阵校验** | [`configs/baselines.yaml`](configs/baselines.yaml)<br>[`configs/checkpoints.yaml`](configs/checkpoints.yaml)<br>[`configs/validate_matrix.py`](configs/validate_matrix.py) | 锁定 8 个 `third_party/` Submodule、15 个活跃 HuggingFace 权重与 7 维排列组合实验矩阵；内置 30 条规则自检与 OOM 预剪枝（3,262 候选 → 2,395 可执行用例） |
| **多卡 Serving 调研与计算器计划** | [`docs/serving-benchmark-plan.md`](docs/serving-benchmark-plan.md) | 第 0–2 步执行路线图：官方 Baseline 与 SOTA 魔改 Submodule 确认清单、7 维排列组合实验矩阵、OpenAI 风格显存计算器设计及多卡 `frame/s` 实测校正方案 |
| **终稿交互式 Survey** | [`survey/index.html`](survey/index.html) | 《MiniMax H3 快了 14 倍，多少功劳属于稀疏注意力？》完整图文交互版（已内嵌 Spark-H3 图 5 原图，支持离线打开、交互示意图、跨硬件 Pareto 切换与组合对照） |
| **架构与算子优化分析** | [`docs/architecture-and-operator-analysis.md`](docs/architecture-and-operator-analysis.md) | 33B Dense DiT 架构参数、第一性原理 FLOPs 推导（27K 拐点）、官方稀疏边界核对，以及三大算子数学优化方向（Cube 前缀和 / Fused Exact Top-P / Error-Bounded PV） |
| **交互式架构图（官方开源版）** | [`diagrams/minimax-h3.html`](diagrams/minimax-h3.html)<br>[`diagrams/h3-operators.html`](diagrams/h3-operators.html) | 使用 Archify 绘制的官方开源 H3-Base 整体架构图与单层算子（$N=65,536$）计算瓶颈图，两张 HTML 支持离线互相点击跳转 |
| **单算子端到端收益估算器** | [`diagrams/h3-latency-explorer.html`](diagrams/h3-latency-explorer.html) | 基于 StripeAttn 表 A1（4×H100，768p，10.125s）的交互式单算子耗时降幅 vs. 端到端加速计算器 |
| **阶段性调研报告与实验计划** | [`reports/survey_report_v1_plain.html`](reports/survey_report_v1_plain.html)<br>[`reports/survey_report_v1.html`](reports/survey_report_v1.html)<br>[`reports/survey_plan_v1.html`](reports/survey_plan_v1.html) | v1 讲人话版调研报告、v1 原始技术底稿（含 WP0–WP3 实测执行计划）、以及面向 H20 / H800 / B200 的 v1 调研与变量规划 |
| **算子原型验证脚本** | [`experiments/h3_route_checks.py`](experiments/h3_route_checks.py) | 三个算子数学方向的 NumPy 数值对照测试（Cube 路由前缀和、Top-P 三段划分与 recovery、PV 误差上界与在线误差预算） |

---

## 核心结论速览

1. **计算瓶颈**：H3 单层 Attention 与其余主要矩阵乘法（QKVO + SwiGLU FFN）的 FLOPs 比值为 $N / 26880$，序列超过约 **27K** 后 Attention 成为最大算力瓶颈（64K 时理论占比 **70.9%**；4×H100 10.125s 视频实测占 DiT 去噪耗时的 **66.4%**）。
2. **官方稀疏边界**：MiniMax 在训练最后阶段引入了原生稀疏注意力，但截至 2026-12-18 开源的 H3 推理代码仅提供 **Full Attention**。
3. **拆解「快了 14 倍」**：公开实测里，单张 B200 生成 5 秒 768p 视频，原版 H3 为 132.5 s，四步全注意力蒸馏版降到 18.3 s，四步稀疏版为 16.2 s——短片加速的大头来自**减少去噪步数**，稀疏注意力的边际收益会随视频变长显著放大，且与缓存类优化并非线性叠加。
4. **多卡并非越多越快**：对四步模型生成 5 秒短片，8×B200 反而慢于 4×B200；拉长到 15 秒时 8 卡优势才重新显现。
5. **算子研究切入点**：优先验证 **Fused Exact Top-P**（对齐 CubeSA 共享 token 索引）与 **Error-Bounded Attention PV**（直接消减 Attention 主体 PV 计算）。

---

## 官方开源版架构预览

### 模型整体架构（H3-Base）

![MiniMax H3-Base 整体架构](diagrams/previews/minimax-h3-light.png)

### Transformer 单层算子与计算瓶颈（$N = 65,536$）

![MiniMax H3 单层算子瓶颈](diagrams/previews/h3-operators-light.png)

> 深色模式预览位于 [`diagrams/previews/minimax-h3-dark.png`](diagrams/previews/minimax-h3-dark.png) 与 [`diagrams/previews/h3-operators-dark.png`](diagrams/previews/h3-operators-dark.png)；完整交互图请直接在浏览器打开 [`diagrams/minimax-h3.html`](diagrams/minimax-h3.html) 和 [`diagrams/h3-operators.html`](diagrams/h3-operators.html)。

---

## 运行原型数值验证与配置校验

```bash
# 1. 第 0 步：校验 Baseline 清单、30 条硬排除规则与可执行排列组合矩阵
python3 minimax-h3/configs/validate_matrix.py

# 2. 第 1 步：运行解析显存/Roofline 模型与 22 VRAM / 23 FPS 公开锚点回归测试
node minimax-h3/calculator/verify_model.mjs

# 3. 更新校准数据后重新打包自包含 HTML 计算器
python3 minimax-h3/calculator/build_calculator.py

# 4. 算子路由与误差上界 NumPy 验证
python3 minimax-h3/experiments/h3_route_checks.py
```
