# 为什么重跑 SGLang

首轮在两种引擎上都填了数字 18，但量纲不同。Omni 本地封装以 `-crf 18` 调 x264；SGLang 的 `output_compression` 则是 0–100 的**质量值**。[编码器实现](https://github.com/sgl-project/sglang/blob/4775d5672993396156efed5e87f1d007e8715b3a/python/sglang/multimodal_gen/runtime/postprocess/video/encoder.py)按 `int((1-quality/100)*51)` 转换，18 实际是 **CRF 41**。在首轮 MP4 的 x264 SEI 中读到了这一差异。

- [首轮冻结评分](https://github.com/chrono-yangshendeng/vchrono/commit/068fca4b7f7568c837d94b4b8a2ff0f67ba0c992)、[解码表](pilot/ratings.json)和[逐片码流证据](pilot/encoding.json)保留用于审计。首轮 5 秒 BF16 对比 7 胜 / 4 平 / 1 负，MAGI-2 加速档相对自身 BF16 的细节项 11 负。由于 CRF 混杂，**不能**作为模型排序或量化代价的依据。
- 正式轮保留已验证 CRF 18 的 18 条 Omni 原片，SGLang 全量使用 `output_compression=64` 重生，逐片读取 x264 参数。不是在损失细节的文件上重新转码。原来的请求矩阵、提示词、首帧、种子和门禁不变。原生帧率、画幅、B 帧设置和模型管线仍不同，不声称逐像素无损。
- 正式轮重新按场景随机排列、隐藏标签，再冻结评分。评审已见过首轮画面，存在记忆与风格识别偏差。两轮结果不是独立评委，也不扩大样本量。语音检测、关键点与重编码分析均为补充检查，不反向改分。
