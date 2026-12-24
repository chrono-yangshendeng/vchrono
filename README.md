<img src="assets/icon.svg" width="64" height="64" alt="">

# vchrono

视频生成模型推理性能调研、稀疏注意力评测与算子级优化研究仓库。

## 研究专题

- **[`minimax-h3/`](minimax-h3/README.md)** — MiniMax H3（33B Dense 音视频 DiT）架构剖析、公开推理性能调研（SGLang / vLLM-Omni / InferenceX）、训练免微调与后训练稀疏注意力综述、交互式架构图及算子优化数值原型。
  - 多卡 Serving 计划与排列组合配置矩阵：[`minimax-h3/docs/serving-benchmark-plan.md`](minimax-h3/docs/serving-benchmark-plan.md)
  - 交互图文版 Survey：[`minimax-h3/survey/index.html`](minimax-h3/survey/index.html)
  - 架构与算子数学优化文档：[`minimax-h3/docs/architecture-and-operator-analysis.md`](minimax-h3/docs/architecture-and-operator-analysis.md)
  - Archify 交互式架构图：[`minimax-h3/diagrams/minimax-h3.html`](minimax-h3/diagrams/minimax-h3.html) · [`minimax-h3/diagrams/h3-operators.html`](minimax-h3/diagrams/h3-operators.html)
  - 阶段性调研报告与实验计划：[`minimax-h3/reports/`](minimax-h3/reports/)
  - 算子优化 NumPy 验证：[`minimax-h3/experiments/h3_route_checks.py`](minimax-h3/experiments/h3_route_checks.py)
