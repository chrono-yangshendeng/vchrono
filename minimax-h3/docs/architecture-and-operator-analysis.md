# MiniMax H3 架构剖析、计算瓶颈与算子级数学优化方向

> 整理时间：2026-12-18 ～ 2026-12-20（基于截至 2026-12-20 的公开配置、源码与论文实测，尚未在本机/集群启动新的 GPU 实验）。

---

## 一、MiniMax H3 官方开源架构（H3-Base）

MiniMax H3 是一个**音视频联合生成的多模态 Diffusion Transformer（DiT）**。所有模态（文本、参考图/视频/音频、视频噪声、音频噪声）在打包后共享同一套 Transformer 主干。

```text
文本 ─────── Qwen3-VL-32B ───────┐
参考图片 ─── Visual VAE ──────────┤
参考视频 ─── Visual VAE ──────────┤
参考音频 ─── Audio VAE ───────────┤
视频噪声 ─────────────────────────┤
音频噪声 ─────────────────────────┘
                 ↓
       Packed Multimodal Tokens
                 ↓
    ┌────────────────────────────┐
    │      RMSNorm + AdaLN       │
    │      QKV Projection        │
    │      QK Norm + 3D RoPE     │
    │      Bidirectional MHA     │ × 50 层
    │      Output Projection     │
    │      RMSNorm + AdaLN       │
    │      SwiGLU FFN            │
    └────────────────────────────┘
                 ↓
       多轮扩散去噪
                 ↓
     Video VAE       Audio VAE
          ↓               ↓
         视频           立体声
```

### 核心模型参数

参考：[官方架构说明](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/README.zh-CN.md) · [官方模型配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/transformer/config.json) · [Diffusers 实现](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py)

| 参数 | H3-Omni-Transformer |
| --- | --- |
| 参数量 | 33B Dense |
| AdaLN 参数 | 约 13B，可预计算缓存 |
| Transformer 层数 | 50 |
| Hidden size ($D$) | 5376 |
| Attention heads | 56 |
| Head dim | 128 |
| Attention inner dim ($A$) | 7168 |
| FFN 中间维度 ($F$) | 14336 |
| FFN 结构 | SwiGLU |
| Attention 类型 | 双向 MHA（无因果掩码） |
| 位置编码 | 3D MM-RoPE |
| 视频有效空间压缩 | 32×32 |
| 视频时间压缩 | 4× |

交互式架构图见 [`diagrams/minimax-h3.html`](../diagrams/minimax-h3.html) 与 [`diagrams/h3-operators.html`](../diagrams/h3-operators.html)。

### 与算子优化直接相关的架构特性

1. **所有模态共享 Attention 与 FFN**：算子优化收益可直接覆盖完整前向。
2. **无因果掩码**：Attention 需要计算完整的 $N^2$ 交互矩阵。
3. **多轮扩散去噪**：同一段视频需要反复执行数十步去噪，相邻 step 之间存在潜在计算冗余。

### 官方开源边界：原生稀疏注意力公开到了哪一步？

截至 2026-12-18，官方仓库（[MiniMax-H3 README](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.zh-CN.md#L118-L158) 与 [HuggingFace 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3)）与公开说明（[官方发布页](https://www.minimax.io/news/minimax-h3-open-source)）确认：

- 模型设计支持原生稀疏注意力训练与推理，且在**训练最后阶段**引入过原生稀疏注意力。
- **当前官方开源推理路径仅提供 Full Attention**，未披露具体的 block 粒度、选块/Top-K 算法、稀疏率或稀疏 kernel。
- 训练后期原生稀疏 vs. 仅推理期免训练稀疏的路线对比：

| 对比项 | 训练后期引入稀疏注意力 | 仅推理期引入稀疏注意力 |
| --- | --- | --- |
| 训练成本 | 需要继续训练 / 微调 | 无需训练 |
| 模型适应性 | 模型可学习适应稀疏模式 | 依赖原有注意力分布 |
| 高稀疏率下的质量 | 更有潜力保持质量 | 质量损失风险较高 |
| 算法迭代成本 | 较高 | 较低 |
| 适合场景 | 基座模型研发 / 权重微调 | 已有权重推理加速 |
| MiniMax H3 官方路线 | ✅ 已在训练末期采用（开源推理未放出） | 未披露官方采用 |

---

## 二、计算瓶颈：第一性原理推导与 4×H100 实测

### 1. 第一性原理 FLOPs 推导

设总序列长度为 $N$，隐藏维度 $D=5376$，Attention 内部维度 $A=7168$，FFN 中间维度 $F=14336$。单层前向主要矩阵乘法 FLOPs 为：

$$
\begin{aligned}
C_{\mathrm{Attention}} &= 4N^2A \\
C_{\mathrm{QKVO}} &= 8NDA \\
C_{\mathrm{FFN}} &= 6NDF
\end{aligned}
$$

因此 Attention 与其余主要线性层计算量之比为：

$$
\frac{C_{\mathrm{Attention}}}{C_{\mathrm{QKVO}} + C_{\mathrm{FFN}}}
= \frac{4N^2A}{8NDA + 6NDF}
= \frac{N}{26880}
$$

也就是说，只要总序列长度超过约 **27K**，Attention 计算量就会超过所有投影与 FFN 之和：

| 序列长度 $N$ | Attention FLOPs 占比 |
| ---: | ---: |
| 16K | 37.9% |
| 32K | 54.9% |
| 64K | 70.9% |
| 128K | 83.0% |
| 256K | 90.7% |

取 $N = 65,536$ 单层估算（详见 [`diagrams/h3-operators.html`](../diagrams/h3-operators.html)）：

| 算子 | 单层计算量 | 占比 |
| --- | ---: | ---: |
| $QK^\top + PV$ | 123.15 TFLOP | **70.9%** |
| SwiGLU FFN | 30.31 TFLOP | 17.5% |
| QKVO 投影 | 20.20 TFLOP | 11.6% |

### 2. 实际 Profiling（4×H100）

[StripeAttn 论文附录表 A1](https://arxiv.org/pdf/2612.12344#page=13) 给出了 JavisBench-mini 上 `4×H100 · 1344×768 · 10.125s · 49 步` 的分阶段实测：

- **Dense H3**（端到端 216.60 s）：全注意力耗时 141.50 s，占 DiT 去噪耗时约 **66.4%**（FFN 33.00 s，投影/Norm/RoPE 24.29 s，Ulysses 通信 8.29 s）。
- **StripeAttn**（端到端 122.57 s）：视频查询注意力降至 39.40 s（Attention 占比降至 **38.6%**），路由与页表仅 4.01 s（约 **3.4%**），FFN（33.57 s）与投影/Norm/RoPE（25.45 s）上升为新的主要瓶颈。

可在 [`diagrams/h3-latency-explorer.html`](../diagrams/h3-latency-explorer.html) 中交互调节单项算子降幅，观察理论端到端加速上限。

> **核心研究判断**：若仅加速本身占比已很小的 Top-K 路由，端到端收益天花板较低；若能用算法/数学手段**改变或消减后续 Attention 主体的计算量**，收益空间会大得多。

---

## 三、三大算法与数学级算子优化方向

三个方向的合成数据参考算法与等价/上界验证均已实现于 [`experiments/h3_route_checks.py`](../experiments/h3_route_checks.py)（以下均为实数/参考实现验证，尚待真实 H3 激活分布与 GPU kernel 实测）。

### 方向一：精确 Cube Sparse Attention 路由（消除两次完整排序）

- **落地难度**：最低，最直接对应社区已有实现（SGLang [PR #34893](https://github.com/sgl-project/sglang/pull/34893)，[`cube_sparse_attn/mask.py` L794–L954](https://github.com/sgl-project/sglang/blob/main/python/sglang/multimodal_gen/runtime/layers/attention/backends/cube_sparse_attn/mask.py#L794-L954)）。
- **原始流程痛点**：将视频按 $4\times4\times4$ 划分为 64-token cube，对每 head 计算 $\bar q_i, \bar k_j$ 与打分矩阵 $S_{ij}=\bar q_i^\top\bar k_j / \sqrt{128}$ 后，先做一次完整 `Stable Argsort` 取 Top-K，再展开为物理 KV block、去重拼接固定 block，**再做一次完整 `Stable Sort`** 才送入 FlexAttention。官方 PR 在 2×H100（4s 视频、8 步）测试中，Dense 用 16.51 s，混合稀疏反用 19.67 s，路由开销是主要原因之一。
- **数学优化（Selection + 加权前缀和）**：
  下游只需要按物理地址升序排列的 block 列表。设第 $j$ 个语义 cube 对应 $c_j$ 个连续物理 block，起始地址为 $o_j$。先通过线性时间选择找到精确第 $k$ 大阈值并按原始下标处理同分项，得到选中标记：
  $$
  m_j = \mathbf{1}[j \in \mathrm{TopK} \cup \mathrm{Base}]
  $$
  直接计算加权前缀和：
  $$
  p_j = \sum_{t<j} m_t c_t
  $$
  再写出：
  $$
  \mathrm{out}[p_j + r] = o_j + r,\qquad 0 \le r < c_j
  $$
  输出天然按物理地址升序且无重复，同时省掉两次完整排序以及去重/拼接临时张量，并保持与原路由策略逐元素等价。
- **验证状态**：`check_cube` 在 4,096 组随机输入（含全零同分、量化同分、单 cube 跨多物理块、必选块与 Top-K 重叠）上全部匹配。
- **边界说明**：cube 数量通常在几百到几千量级，更适合做融合与前缀和，不一定需要复杂范数剪枝。

### 方向二：Fused Exact Top-P（精确概率质量选择）

- **对标论文**：[CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers](https://arxiv.org/abs/2612.25814)（2026-12-16）。CubeSA 让 64-token query cube 共享一份 **token 级** KV 索引（90% 稀疏率下，64×64 块级 oracle 召回 76.0% 注意力质量，共享 token 列表 oracle 可达 87.5%），并采用 **Top-P** 而非固定 Top-K。
- **痛点**：Top-P 要找最短高分前缀使得 $\sum_{i\in I} e^{s_i} \ge p \sum_j e^{s_j}$。现有实现通过采样直方图近似估计阈值并限制候选容量，且需要物化完整分数矩阵（64K 视频 token、64-query 共享、8 heads 的 BF16 分数矩阵即占约 **1 GiB**）。
- **精确三段划分 + Recovery 算法**：
  通过采样预测上下门限 $(l, u)$，将 key 划分为：
  $$
  H = \{s_i > u\},\qquad B = \{l \le s_i \le u\},\qquad L = \{s_i < l\}
  $$
  令 $Z = \sum_i e^{s_i}$，$M(X) = \sum_{i\in X} e^{s_i}$。只要满足：
  $$
  M(H) < pZ \le M(H) + M(B)
  $$
  则 $H$ 全部入选、$L$ 全部淘汰，只需对窄边界集合 $B$ 做精确前缀选择；不满足条件的行回退到 recovery。可将计数直方图替换为指数权重直方图，并在 GEMM epilogue 融合总质量累加，避免分数矩阵落显存。
- **验证状态**：`check_mass` 在 4,096 组测试中验证了命中三段条件与回退 recovery 的精确等价性（采用无浮点累加顺序误差的整数指数权重）。

### 方向三：Error-Bounded Attention（带确定性误差上界的 PV 近似）

- **相关工作**：[BLASST](https://arxiv.org/abs/2512.12087)、[Sol-Attn](https://arxiv.org/abs/2607.24027)、[Triage](https://arxiv.org/abs/2610.35706)。
- **数学推导**：
  对单个 KV block $B$，令 $a_j = e^{s_j}$，$M = \sum_{j\in B} a_j$，$\bar V = \frac{1}{|B|}\sum_{j\in B} V_j$。若用单向量乘积 $M\bar V$ 近似整个 block 的矩阵乘 $\sum_{j\in B} a_j V_j$，则严格误差为：
  $$
  E_B = \sum_{j\in B}\left(a_j - \frac{M}{|B|}\right)(V_j - \bar V)
  $$
  由 Cauchy-Schwarz 不等式可得确定性上界：
  $$
  \|E_B\|_2 \le \sqrt{M\left(a_{\max} - \frac{M}{|B|}\right)} \cdot \|V_B - \bar V\|_F
  $$
- **算法直觉**：
  - $M$ 与 $a_{\max}$ 在 FlashAttention 的 online softmax 中免费获得；$\|V_B - \bar V\|_F$ 与 $\bar V$ 可按 KV block 预计算。
  - block 内注意力权重越均匀或 Value 越相似，上界越小。
  - 在 FlashAttention 主循环中维护与 softmax 分母同尺度的累计误差上界（debt）：当 `debt + cost <= eps * Z` 时用 $M\bar V$ 跳过该 tile 的 PV MMA，否则执行完整 PV MMA，从而在实数算术意义下保证最终输出 $L_2$ 误差不超过 $\epsilon$。
- **验证状态**：`check_pv` 验证了 8,192 个随机 block 的单块误差界，`check_budget` 验证了 2,048 个 query 的在线误差预算控制。
- **主要风险与待验项**：真实 H3 激活上的上界紧度、整个 Tensor Core tile 共同通过判定的命中率、判定开销与跳过 PV 收益的净差值，以及第一版仍需计算完整 $QK^\top$ 的上限约束。

---

## 四、其他潜在算子优化清单

| 方向 | 数学 / 算法突破口 | 优先级 |
| --- | --- | --- |
| Cube Top-K 路由 | 精确选择 + 加权前缀和，消除两次排序 | P0 |
| Token 级 Top-P | 概率质量三段门限 + recovery + 融合打分 | P0 |
| Error-Bounded Attention PV | Cauchy-Schwarz 误差上界 + 在线误差预算 | P0 |
| 跨去噪步复用 | 利用相邻 step 的 Q/K 变化量证明部分选块仍然有效 | P1 |
| SwiGLU FFN | 先算 gate，按激活与权重范数上界跳过部分 Up / Down Projection | P1 |
| Token 重排 | 利用 Transformer 置换等变性，单次重排跨 50 层复用 | P1 |
| AdaLN / RoPE / RMSNorm | 算子融合，降低 HBM 访存带宽压力 | P2 |

---

## 五、下一步首轮真实激活采集建议

若进一步推进上述算子立项，优先在 H3 真实推理中采样不同 layer / head / denoising step 的 QKV 并量化三项指标：

1. Top-P 边界候选集合 $B$ 的占比与 recovery 触发率。
2. 给定输出绝对误差预算 $\epsilon$，可整 tile 跳过的 PV 比例。
3. 对比 FA3 / FA4 与现有稀疏后端，路由 + Attention 总耗时的净下降幅度。
