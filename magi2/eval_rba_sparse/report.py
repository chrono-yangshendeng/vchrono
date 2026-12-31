"""Render the measured tables, figures and reviewed observations into results.md."""

from statistics import median

from corpus import HERE, LABEL, entry, key, load
from measure import CONFIG

DATA = load(HERE / "data.json")
PAIRS = load(HERE / "paired.json")
COPY = load(HERE / "findings.json")
DIAG = load(HERE / "diagnostics.json")["results"]
ROWS = {r["id"]: r for r in DATA["rows"]}
PRIMARY = (
    "D",
    "V",
    "H",
    "P",
    "P15",
    "R4B",
    "O",
    "OX",
    "ON",
    "OS",
    "ONS",
    "S",
    "SO",
    "SF",
    "SU",
    "S4B",
)
DOC = []


def put(*blocks):
    DOC.extend(blocks)


def num(val, places=2):
    return f"{val:.{places}f}" if val is not None else "—"


def table(labels, rows):
    def line(values):
        assert len(values) == len(labels)
        return "| " + " | ".join(str(v).replace("|", r"\|") for v in values) + " |"

    put("\n".join([line(labels), line(["---"] * len(labels)), *map(line, rows)]))


def hot(group, sec=10, size=720):
    k = f"{group}_P02_{sec}s_{size}"
    return ROWS.get(k + "_repeat") or ROWS.get(k, {})


def print_figure(name, caption):
    put(f"![{caption}](charts/{name}.png)")


def overview():
    d, v, h, p = [hot(k)["time_s"] for k in ("D", "V", "H", "P")]
    s = DATA["summary"]
    put(
        "# RBA-MAGI-2 与 SparseEngine 独立评测",
        COPY["lead"],
        "[下载离线交互报告](index.html) · [逐请求数据](measurements.csv) · [质量配对](quality.csv) · [配置及复现](README.md) · [同步对比片](grids/)",
        f"**10 秒穿窗追骑**：Dense {d:.2f} s → v5 {v:.2f} s → Hybrid {h:.2f} s → Protect104 {p:.2f} s。"
        f"总提速 {d / p:.2f}×。其中 v5 省 {d - v:.2f} s，视频跳算与分片方案省 {v - h:.2f} s，稀疏注意力再省 {h - p:.2f} s。"
        "后两级会改变输出。各级均为独立进程，差值不是核函数独立耗时。",
        f"主测 {s['count']} 条完整请求、{s['frames']:,} 帧、{s['samples']:,} 个采样时刻，"
        f"计时段 {s['timed_gpu_h']:.2f} GPU·h。含完整形状预热和复测；不含初始化、失败、双副本、预实验或历史样本，不能当作总账单。",
        f"其中 {len(PAIRS['repeats'])} 组同进程首条与复测，"
        f"{sum(p['mp4_equal'] for p in PAIRS['repeats'])} 组 MP4 哈希一致。"
        "不一致的三组均为四卡 RBA FP8。另有 8 条来自两套四卡同时运行的请求，单独按墙钟计吞吐。",
        f"NVML 与进程树 RSS 目标每 100 ms 采样。各请求平均间隔的中位数 {s['median_request_mean_gap_ms']:.2f} ms；"
        f"共 {s['gaps_gt150']} 个间隔超过 150 ms，最长 {s['max_gap_ms']:.1f} ms。峰值为采样最大值，可能漏掉短暂尖峰。",
    )
    for title, body in COPY.get("decisions", []):
        put(f"**{title}**　{body}")
    put(
        "## 单请求延迟、吞吐与显存",
        "P02，720p 25 fps。优先同进程复测。5 / 10 / 15 秒各 126 / 250 / 378 帧；其余列均为 10 秒。— 表示该配置没有对应的成功请求。",
    )
    rows = []
    for group in PRIMARY:
        r = hot(group)
        times = [hot(group, t) for t in (5, 10, 15)]
        if not any(times):
            continue
        rows.append(
            [
                f"{group} · {LABEL[group]}",
                CONFIG["profiles"][group]["n"],
                *(
                    num(x.get("time_s")) + ("*" if x.get("change") else "")
                    for x in times
                ),
                *(
                    num(r.get(k))
                    for k in ("denoise_s", "fps", "peak_gib", "mean_w", "cost")
                ),
            ]
        )
    table(
        ["系统", "卡", "5s", "10s", "15s", "去噪 s", "帧/s", "GiB", "W/卡", "USD/min"],
        rows,
    )
    put(
        "星号表示该点有额外适配："
        + "；".join(
            f"{g} {t}s：{hot(g, t)['change']}"
            for g in PRIMARY
            for t in (5, 10, 15)
            if hot(g, t).get("change")
        )
        + "。R 表示 40 层中常驻层数；解码前回收只释放分配器闲置块。"
    )
    print_figure("scaling", "实测、GB200 历史与 B300 公开对照 · 延迟与生成帧率")
    put(
        "A1 同场景与首轮标准样例分列。历史 H3 为 24 fps、49 更新，画布 1280×704 或 1344×768；旧 H3 八卡跨节点只有 5 秒点，不连出不存在的曲线。",
        "外部 B300 不是本机请求。RBA 博客 65.963 s / 203.22 GiB 与新版 README 173.44 GiB 不是一条记录；Omni 是不含 MP4 的分配器峰值。SGLang 自报为四卡，八卡 29.26 秒仅是 RBA 报告的 102 帧去噪对照。[原文与口径](external.json)。",
    )
    put(
        " · ".join(
            f"[{k}]({url})"
            for k, url in load(HERE / "external.json")["sources"].items()
        )
    )
    print_figure("efficiency", "10 秒 · 每卡效率与成本，双副本为实测")
    print_figure("efficiency_5s", "5 秒 · 并发收益与历史跨节点八卡 H3 对照")
    put(
        "示例 $5 / GPU·h。成本 = 计时秒数 × 卡数 × 每卡时单价 ÷ (60 × 请求片长秒数 × 产出条数)。不含空闲、启动、主机、网络和存储。"
    )
    put("### 10 秒关键阶段与执行证据")
    table(
        [
            "档位",
            "条件 s",
            "去噪 s",
            "解码 s",
            "封装 s",
            "FI / 秩",
            "Sol / 秩",
            "帧/s/卡",
            "RSS Σ GiB",
        ],
        [
            [
                g,
                *(
                    num(r.get(k))
                    for k in ("encode_s", "denoise_s", "decode_s", "mux_s")
                ),
                r.get("flashinfer") or "—",
                r.get("sol_calls") or "—",
                num(r["per_gpu"], 3),
                num(r["rss_gib"], 1),
            ]
            for g in PRIMARY
            if (r := hot(g))
        ],
    )
    put(
        "RBA、Omni 为 rank 0 CUDA 事件及本地封装墙钟；SGLang 统一为原生阶段秒数，服务端封装计入 E2E、未单列。条件、准备、同步与轮询覆盖不同，阶段之和不要求等于 E2E。FI 是单秩本地专家模块的调用次数；Sol 是实际走到稀疏返回路径的调用数，两者不可相加。"
    )
    if (HERE / "dual/summary.json").exists():
        rows = []
        for x in load(HERE / "dual/summary.json"):
            t = x["sec"]
            one = hot("S4B", t)
            rows.append(
                [
                    t,
                    num(x["start_skew_ms"]),
                    " / ".join(num(y) for y in x["latencies"]),
                    num(x["wall_s"]),
                    num(x["fps"], 3),
                    num(x["per_gpu"], 3),
                    num(x["fps"] / (2 * one["fps"]), 3),
                    num(x["gpu_seconds_per_video"] * 5 / (60 * t)),
                ]
            )
        put(
            "**同机两个独立服务**。两个 4 卡副本在发请求前各自到达屏障。墙钟取最早发出至最晚完成，总帧率按两条总帧数除以墙钟。扩展效率为总帧率 ÷ 两倍单独四卡帧率。"
        )
        table(
            [
                "秒",
                "发出差 ms",
                "两条延迟 s",
                "墙钟 s",
                "总帧/s",
                "帧/s/卡",
                "扩展效率",
                "USD/min",
            ],
            rows,
        )
        put(
            "比较的是两条不同的服务路线，不能把 Mixed 与八卡 BF16 的差额全部记作并发收益。"
            "10 秒双副本的 1.038 是一次热态观测，比 1 稍大并不证明超线性扩展。"
        )


def four_cards(extensions):
    put("### 四卡 SM100：能否运行，与是否逐位重现")
    for title, body in COPY.get("four_cards", []):
        put(f"**{title}**　{body}")
    stats = []
    for t, size in ((2, 720), (10, 540), (5, 720), (10, 720), (15, 720)):
        first = f"R4B_P02_{t}s_{size}"
        if first not in ROWS:
            continue
        r = hot("R4B", t, size)
        calls = entry(r["id"])["evidence"]["ranks"][0]["calls"]
        repeat = ROWS.get(first + "_repeat")
        q = extensions["pairs"].get(f"{first}_repeat:{first}", {})
        stats.append(
            [
                f"{t}s · {size}p",
                num(ROWS[first]["time_s"]),
                num((repeat or {}).get("time_s")),
                num(r["peak_gib"]),
                calls["hopper_chunked_sdpa"],
                calls["hopper_grouped_moe_fp8"],
                calls.get("hopper_FA_fallback", 0),
                ("相同" if repeat["sha256"] == ROWS[first]["sha256"] else "不同")
                if repeat
                else "—",
                num(q.get("lpips"), 4),
                num(q.get("pcm_cos"), 4),
            ]
        )
    if stats:
        table(
            [
                "FP8",
                "首条 s",
                "复测 s",
                "GiB",
                "SDPA",
                "分组 MoE",
                "FA 回退",
                "MP4",
                "两次 LPIPS",
                "两次 PCM",
            ],
            stats,
        )
        put(
            "SDPA、FP8 分组 MoE 与顶层 FA 回退列是 rank 0 的函数调用次数，不是 CUDA kernel 数。"
            "GiB 和调用数优先取复测。最后三列对照同一进程两次请求，不是相对 Dense。"
        )
    four = []
    for sec in (5, 10, 15):
        fp, mixed = hot("R4B", sec), hot("S4B", sec)
        if not fp or not mixed:
            continue
        four.append(
            [
                sec,
                num(fp["time_s"]),
                num(mixed["time_s"]),
                f"{fp['time_s'] / mixed['time_s']:.2f}×",
                num(fp["peak_gib"]),
                num(mixed["peak_gib"]),
                mixed["change"] or "常驻",
            ]
        )
    if four:
        table(
            [
                "秒",
                "FP8 s",
                "Mixed s",
                "FP8 / Mixed",
                "FP8 GiB",
                "Mixed GiB",
                "Mixed 条件",
            ],
            four,
        )
        put(
            "两列均在同机四卡上测量。FP8 不跳视频步，Mixed 有 Sol 与 S5；比值是部署方案间的延迟比，不是两个量化格式的独立提速。"
        )
    if "four_card" in extensions:
        put(
            "![同机穿窗 · 分时长依次为八卡 Dense、四卡 FP8 首条与复测、四卡 Mixed（仅列成功项）](sheets/four.png)"
        )


def ablation():
    put("## RBA：实际路径和消融")
    for title, body in COPY["policy"]:
        put(f"**{title}**　{body}")
    print_figure("ablation", "5 秒和 10 秒消融瀑布 · KV 与设备峰值分别计量")
    print_figure("thermal", "2 / 5 / 10 / 15 秒及 540p 预览 · 同进程完整形状首条与复测")
    rows = []
    for group in ("D", "V", "H", "P"):
        points = [
            hot(group, t, size)
            for t, size in ((2, 720), (10, 540), (5, 720), (10, 720))
        ]
        points.append(hot("P15" if group == "P" else group, 15))
        rows.append(
            [
                LABEL[group],
                *[f"{num(r.get('time_s'))} / {num(r.get('peak_gib'))}" for r in points],
            ]
        )
    table(["秒 / GiB", "2s", "540p 10s", "5s", "10s", "15s"], rows)
    put(
        "最后一行 15s 是 P15 宽表实验。540p 档实际 896×512、12.5 fps、125 帧。2s 和 4s 是截短的穿窗提示词，仅作容量和策略探针。"
    )
    rows = []
    for g in ("StockD", "StockV", "Stock", "D", "V", "H", "P", "P15", "LX", "HX"):
        for sec in (
            (4, 5, 10)
            if g == "Stock"
            else (5,)
            if g.startswith("Stock")
            else (15,)
            if g == "P15"
            else (10,)
        ):
            r = hot(g, sec)
            if r:
                rows.append(
                    [
                        f"{g} {sec}s",
                        num(r["time_s"]),
                        r["resolved"] or "dense",
                        r["v5_calls"],
                        r["donated_rows"],
                        r["long_neon"],
                        r["sparse_calls"],
                        num(r["kv_gib"], 3),
                        num(r["torch_alloc_gib"]),
                        num(r["peak_gib"]),
                    ]
                )
    table(
        [
            "档位",
            "E2E s",
            "选择器",
            "v5",
            "调出行",
            "Long Neon",
            "稀疏",
            "KV GiB",
            "分配 GiB",
            "NVML GiB",
        ],
        rows,
    )
    put(
        "调用数为 rank 0，调出行为跨秩求和，分配为各秩最大 PyTorch allocated。加载权重后的设备保留、通信和分配器缓存也会进入 NVML。"
    )
    exact = [r for r in DATA["summary"]["exactness"] if r["left"].startswith("D_")]
    matches = sum(r["rgb_equal"] and r["pcm_equal"] and r["mp4_equal"] for r in exact)
    steps = sum(r["step_hash_count"] for r in exact)
    different = sum(len(r["different_steps"]) for r in exact)
    put(
        f"**无损核验**：D ↔ V 有 {matches}/{len(exact)} 对请求的封装前 RGB、PCM 与最终 MP4 的 SHA-256 均一致。"
        f"其中含同输入的重复请求，并非 14 个不同提示词。启用轨迹采样的请求中，{steps} 对视频和音频速度张量的逐步哈希有 {different} 步不同。未采集的步骤不计入分母。"
        "这是固定提示、模型与硬件下的实证，不是对任意输入的证明。[逐条哈希核对](summary.json) · [同进程复测](paired.json)。"
    )
    a, b = hot("LX"), hot("HX")
    if a and b:
        put(
            f"**分片是否真省 30 GiB？** 固定 18 个专家层经相同主存策略搬运，10 秒 F2B2 → F0B0 的 KV 为 {a['kv_gib']:.3f} → {b['kv_gib']:.3f} GiB，"
            f"少 {a['kv_gib'] - b['kv_gib']:.3f} GiB；最大分配少 {a['torch_alloc_gib'] - b['torch_alloc_gib']:.2f} GiB，NVML 少 {a['peak_gib'] - b['peak_gib']:.2f} GiB。"
            f"端到端速度比 {a['time_s'] / b['time_s']:.3f}×。两端的缓存层数、有效行、外推和视频计算量也不同。不能用这个数直接替换 B300 公布的峰值差。"
        )
        table(
            [
                "秒",
                "LX → HX 时间 s",
                "KV GiB",
                "PyTorch 分配 GiB",
                "NVML GiB",
                "NVML 降幅 GiB",
            ],
            [
                [
                    sec,
                    *[
                        f"{left[col]:.2f} → {right[col]:.2f}"
                        for col in ("time_s", "kv_gib", "torch_alloc_gib", "peak_gib")
                    ],
                    num(left["peak_gib"] - right["peak_gib"]),
                ]
                for sec in (5, 10, 15)
                if (left := hot("LX", sec)) and (right := hot("HX", sec))
            ],
        )
    tiles = [load(f) for f in sorted((HERE / "tiles").glob("rank_*.json"))]
    if tiles:
        put(
            f"**分块单测**：取第 2 层各秩真实专家权重，随机输入和合成 top-8 路由，"
            f"Long Neon 227,824 行分块前后对比 {sum(t['elements'] for t in tiles):,} 个 BF16 元素，"
            f"不等 {sum(t['different_bf16'] for t in tiles)} 个；另在 343,240 行对照 gate 32k / 64k 分块（含归并），"
            f"不等 {sum(t['direct']['different_bf16'] for t in tiles)} 个。[八秩记录](tiles/)。这不验证 15 秒稀疏预算的感知质量。"
        )
    extensions = load(HERE / "extensions.json")
    four_cards(extensions)
    put("### 扩容、四卡与缓存的额外质量审计")
    table(
        ["面板外输出 → 参考", "帧数", "PSNR", "SSIM", "LPIPS", "PCM", "STFT"],
        [
            [
                k.replace(":", " → "),
                v["frames"],
                num(v["psnr_db"]),
                *(num(v[m], 4) for m in ("ssim", "lpips", "pcm_cos", "stft_cos")),
            ]
            for k, v in extensions["pairs"].items()
        ],
    )
    put(
        "独立于下文 12 对。PSNR 为无穷时显示 —；可按 [文件指纹](extensions.json) 区分完全相同与未测。"
    )
    if "sheet_sha256" in extensions:
        put("![15 秒宽表实验 · 同时刻画面，不代表上游支持](sheets/long.png)")
    put(
        "### 15 秒穿窗 · 同机六档",
        COPY["long_comparison"],
        "[八卡四宫格](grids/P02_15s.mp4) · [四卡 FP8 首条与复测](grids/P02_15s_four.mp4)。"
        "原片 378 帧全部计分；展示用四宫格按请求时长截到 375 帧。",
        "![长镜头 · Dense、Hybrid、Protect 宽表与 SGLang BF16、D3+S5、D0+S7](sheets/P02_15s.png)",
    )
    put("### 容量、策略拒绝与修复")
    for title, body in COPY.get("limits", []):
        put(f"**{title}**　{body}")
    failures = []
    for f in sorted((HERE / "runs").glob("*.json")):
        r = load(f)
        if not r.get("exit"):
            continue
        last = r["events"][-1]["id"] if r["events"] else r["run"].split("_")[0]
        desc = COPY["failures"].get(f.stem, " / ".join(r["failure"]["markers"]))
        failures.append(
            [
                f"[{last}](runs/{f.name})",
                num((r.get("failed") or r["init"])["peak_gib"]),
                desc,
            ]
        )
    put(
        f"以下 {len(failures)} 个单副本进程组以错误退出；若在后续请求失败前已有完整产物，仍保留对应的成功测量。初始化失败不算推理 OOM。"
    )
    table(["中止点", "阶段采样峰值 GiB", "失败和后续处理"], failures)
    put(
        "预实验在独立时间窗内完成两条 5 秒样片。其后 10 秒首轮中断，未与正式轮拼接。[预实验时间线](pilot/interruption.json)。",
        "![预实验单列 · 5 秒穿窗 Dense、Protect 和历史两档，不计入正式汇总](pilot/sheets/P02_5s.png)",
    )


def quality():
    put(
        "## 复杂镜头与对白",
        "9 个场景、12 个输入（8 条 5 秒、4 条 10 秒）。逐条使用同一提示词、seed 42、16 步。先看实际评分原片的速度，避免把穿窗单条热复测代入其他镜头。",
    )
    speeds = []
    for group in ("D", "H", "P", "S4B", "O", "ON", "S", "SF", "SU"):
        values = [f"{group} · {LABEL[group]}"]
        for sec in (5, 10):
            times = [
                ROWS[key(group, scene, t)]["time_s"]
                for scene, t in CONFIG["panel"]
                if sec == t
            ]
            values.extend([num(median(times)), f"{min(times):.2f}–{max(times):.2f}"])
        speeds.append(values)
    table(
        ["系统", "5s 中位 s", "5s 范围", "10s 中位 s", "10s 范围"],
        speeds,
    )
    put("下表为逐片中位数，参考写在箭头右侧；光流无优劣方向。")
    rows = []
    for pair in (
        "H:D",
        "P:D",
        "P:H",
        "S4B:D",
        "O:D",
        "ON:D",
        "S:D",
        "SF:D",
        "SU:D",
        "SF:S",
        "SU:S",
        "ON:O",
        "H:O",
        "P:O",
        "S4B:O",
        "R4B:D",
        "S4B:S",
        "S4B:A1MD3",
        "H:S",
        "P:S",
        "A1MD3:D",
        "A1MD3:A1M",
        "P:A1M",
    ):
        if pair not in PAIRS["groups"]:
            continue
        q = PAIRS["groups"][pair]["all"]
        rows.append(
            [
                pair.replace(":", " → "),
                q["n"],
                *(
                    num(q["median"].get(m), p)
                    for m, p in [
                        ("psnr_db", 2),
                        ("ssim", 4),
                        ("lpips", 4),
                        ("pcm_cos", 4),
                        ("stft_cos", 4),
                        ("snr_db", 2),
                        ("flow", 1),
                    ]
                ),
            ]
        )
    table(
        [
            "输出 → 参考",
            "n",
            "PSNR dB",
            "SSIM",
            "LPIPS",
            "PCM",
            "STFT",
            "SNR dB",
            "流 px/s",
        ],
        rows,
    )
    put(
        "D 是 RBA Dense；O、S 分别为同机 Omni、SGLang BF16；A1M 为历史 Omni BF16，A1MD3 为历史 Mixed D3 S5。R4B 仅跑穿窗，不参与全套排名。图中速度取实际评分原片的时钟，非替换为复测值。比较单一近似的影响优先看同引擎参考。跨引擎的初始噪声、构图和声波相位都会改变距离。"
    )
    put(
        "### 换一个 BF16 参考，结论变不变？",
        "差值均为左档减右档，LPIPS 越小越近，音频余弦越大越近。括号内是按场景重采样的 95% 区间；计数为左档在 12 对中更接近参考的次数。",
    )
    contrasts = []
    for k in (
        "P-H:D",
        "P-S4B:D",
        "P-S4B:S",
        "H-S4B:S",
        "P-S4B:O",
        "P-SF:S",
        "SU-SF:S",
        "P-ON:O",
        "P-A1MD3:A1M",
    ):
        pair, ref = k.split(":")
        row = [pair.replace("-", " − "), ref]
        for metric in ("lpips", "pcm_cos", "stft_cos"):
            q = PAIRS["contrast"][k][metric]
            assert q["pairs"] == len(CONFIG["panel"])
            lo, hi = q["interval95"]
            count = q["lower" if metric == "lpips" else "higher"]
            row += [
                f"{q['mean_scene_delta']:+.4f} ({lo:+.4f}, {hi:+.4f})",
                f"{count}/{q['pairs']}",
            ]
        contrasts.append(row)
    table(
        ["两档", "参考", "Δ LPIPS ↓", "画面", "Δ PCM ↑", "波形", "Δ STFT ↑", "频谱"],
        contrasts,
    )
    put(
        "同一场景的不同片长先平均；再按 9 个场景有放回重采 10,000 次。单种子、单观察者，不是人工偏好置信度。"
    )
    print_figure("quality", "全帧画面和未平移音频相对 Dense 的距离与端到端延迟")
    print_figure("speech", "语音活动、两人可见时的左右嘴形曲线与识别误差")
    rows = []
    asr = load(HERE / "speech.json")["results"]
    for group in ("D", "H", "P", "S4B", "O", "ON", "S", "SF", "SU"):
        aud = [
            key(group, scene, t)
            for scene, t in [("P09", 5), ("P10", 5), ("P10", 10), ("WOK", 10)]
        ]
        if not all(k in DIAG and k in asr for k in aud):
            continue
        rows.append(
            [
                group,
                *(num(100 * asr[k]["cer"], 1) for k in aud),
                num(median(DIAG[k]["voice_stft_cos"] for k in aud), 4),
                max(DIAG[k]["longest_energy_drop_ms"] for k in aud),
                DIAG[aud[1]].get("common_visible", "—"),
                num(DIAG[aud[1]].get("lip_aperture_mae"), 4),
                num(DIAG[aud[1]].get("lip_aperture_mae_le1"), 4),
            ]
        )
    table(
        [
            "系统",
            "英 5s CER%",
            "中 5s",
            "中 10s",
            "夜市",
            "语音 STFT",
            "能量骤降 ms",
            "共同帧",
            "中 5s 口形 MAE",
            "≤1 MAE",
        ],
        rows,
    )
    put(
        "Whisper small 未喂目标台词。语音 STFT 用 D 的 VAD 区间，取四条中位数；能量骤降为 D 语音且 ≥ −40 dBFS 时测试片低于 −55 dBFS 的最长连续步长。末三列对中文 5 秒，在两片都检出双脸的共同帧上比较唇间距/嘴宽。≤1 复算时剔除任一比值大于 1 的帧。都不能证明逐音素同步或主观音质。[识别和二次切分](speech.json) · [轨迹与诊断](diagnostics.json)。"
    )
    for title, body in COPY.get("perception", []):
        put(f"**{title}**　{body}")
    for name, desc in (
        ("sol", "SGLang 常驻 BF16、D3+S5、D0+S7 与 RBA"),
        ("particles", "火焰、玻璃与蒸汽"),
        ("speech", "中英文对白嘴形"),
        ("detail", "票根、手指、窗台与遮挡"),
    ):
        put(f"![{desc} · 原生裁切](sheets/{name}.png)")
    put(
        "### 逐条检视",
        "先遮标检查 D / H / P 与历史 A1MD3 四行，记录后再揭示配置；再看本轮六行高清表及原图裁切。非独立人工双盲听评。[首次判断](masked.json) · [行序与哈希](review_key.json)。",
    )
    for s, t in CONFIG["panel"]:
        slug = f"{s}_{t}s"
        scene = f"{s} · {CONFIG['scenes'][s]} · {t}s"
        put(
            f"**{scene}**　" + COPY["observations"][f"{s}_{t}"],
            f"![{scene}](sheets/{slug}.png)",
        )


def methods():
    put("## 口径、版本与复现")
    for title, body in COPY["method"]:
        put(f"**{title}**　{body}")
    revs = {
        **{
            k: CONFIG["engines"][k]
            for k in ("RBA-MAGI-2", "vllm-omni", "sglang", "Sana")
        },
        "FlashInfer 多头组件": "1a40e826367b9f0923c3fd18dc03d88633653205",
        **CONFIG["checkpoints"],
        **{f"{k}（仅核对）": v for k, v in CONFIG["nvfp4_check_only"].items()},
    }
    table(
        ["仓库 / 权重", "固定 revision"],
        [[name, f"`{rev}`"] for name, rev in revs.items()],
    )
    table(
        ["实测软件栈", "Python", "Torch", "CUDA", "cuDNN", "Triton", "其他包"],
        [
            [
                label,
                env["python"],
                env["torch"],
                env["cuda"],
                env["cudnn"],
                env["packages"].get("triton", "—"),
                " · ".join(
                    f"{k} {env['packages'][k]}" for k in keys if k in env["packages"]
                ),
            ]
            for label, group, keys in (
                ("RBA", "D", ["flash-attn-4", "cache_dit", "nvidia-cutlass-dsl"]),
                (
                    "Omni",
                    "O",
                    ["vllm", "flashinfer-python", "nvidia-cutlass-dsl", "sol-attn"],
                ),
                ("SGLang", "S", ["flashinfer-python", "flash-attn-4", "sol-attn"]),
            )
            if (matches := sorted((HERE / "runs").glob(group + "_*.env.json")))
            and (env := load(matches[-1]))
        ],
    )
    put(
        "[完整参数及部署](README.md) · [逐进程复现命令](sessions.md) · [候选矩阵与提示词](matrix.json) · [每次启动和依赖](runs/) · [计时与原始 NVML](raw/) · [权重校验](checksums.json) · [原始基线映射](records.py)"
    )


if __name__ == "__main__":
    overview()
    ablation()
    quality()
    methods()
    (HERE / "results.md").write_text("\n\n".join(DOC) + "\n")
