"""Render print-resolution figures using the same observations as the offline page."""

from collections import defaultdict
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from corpus import HERE, LABEL, load

INK, SUB, GRID, BG = "#102939", "#425b6c", "#dce5e9", "#f4f7f8"
TEAL, RED = "#007c70", "#ba4529"
COLORS = {
    "D": "#2b4055",
    "V": "#3565b0",
    "H": "#008986",
    "P": "#cc402b",
    "P15": "#cc402b",
    "Stock": "#736359",
    "StockD": "#97857e",
    "StockV": "#97857e",
    "R4B": "#95541b",
    "R4G": "#b08c5f",
    "L": "#99776a",
    "HX": "#589a92",
    "LX": "#a57052",
    "O": "#6946b7",
    "OX": "#9270ab",
    "ON": "#ab357f",
    "OS": "#af62d1",
    "ONS": "#7d3672",
    "S": "#3a6985",
    "SO": "#648cab",
    "SF": "#0080b5",
    "SU": "#8a2865",
    "S4B": "#d78913",
    "S4G": "#bd6205",
    "dual": "#a4570c",
    "A1M": "#737497",
    "A1MF": "#2d667c",
    "A1MD3": "#c06d12",
    "A1HS": "#117a39",
    "A1H4": "#61a139",
    "oldHS": "#659d58",
    "oldH4": "#43936d",
    "oldH8": "#218466",
    "R20": "#7c709d",
    "FP8": "#787e9c",
    "D3": "#ac6300",
}
fonts = {f.name for f in fm.fontManager.ttflist}
cjk = next(
    f
    for f in ["Hiragino Sans GB", "Noto Sans CJK SC", "PingFang SC", "Arial Unicode MS"]
    if f in fonts
)
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", cjk],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.titlelocation": "left",
        "axes.titleweight": 600,
        "axes.titlepad": 14,
        "legend.frameon": False,
        "axes.unicode_minus": False,
    }
)
DATA = load(HERE / "data.json")
ROWS, Q = DATA["rows"], DATA["quality"]
BY_ID = {r["id"]: r for r in ROWS}
FIG = HERE / "charts"
FIG.mkdir(exist_ok=True)
DUR = (5, 10, 15)
EXTERNAL = list(
    dict.fromkeys(
        r["group"]
        for r in ROWS
        if r["source"] == "external" and r["boundary"] == "pipeline"
    )
)


def chart(title, subtitle, height=12, width=20):
    f = plt.figure(figsize=(width, height), facecolor="white")
    f.text(0.045, 0.97, title, fontsize=23, weight=700, va="top")
    f.text(0.045, 0.918, subtitle, fontsize=12, color=SUB, va="top")
    return f


def axis(f, rect, title, ylabel="", xlabel=""):
    ax = f.add_axes(rect)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.tick_params(length=0, pad=7)
    return ax


def finish(f, name, note):
    f.text(0.045, 0.021, note, fontsize=10.5, color=SUB)
    f.savefig(FIG / (name + ".png"), dpi=180, facecolor="white")
    plt.close(f)


def samples():
    groups = defaultdict(dict)
    for r in ROWS:
        if (
            r["sec"] not in DUR
            or r["scene"] == "WOK"
            or r["boundary"] == "denoise_only"
        ):
            continue
        if r["source"] in ("B1", "A1") and (r["scene"] != "P02" or r["target"] != 720):
            continue
        k = r["group"]
        if r.get("repeat") or r["sec"] not in groups[k]:
            groups[k][r["sec"]] = r
    return groups


def shape(k):
    if k == "dual":
        return "*"
    if k == "P15":
        return "P"
    if k.startswith("ext"):
        return "X"
    if k.startswith("old"):
        return "D"
    if k.startswith("A1") or k in ("R20", "FP8", "D3"):
        return "s"
    return "^" if k in ("S4B", "S4G", "R4B", "R4G") else "o"


def lines(ax, groups, metric):
    for k, values in groups.items():
        if k.startswith("ext"):
            ax.scatter(
                list(values),
                [v[metric] for v in values.values()],
                color="#8c7142",
                marker="x",
                s=58,
                zorder=4,
            )
            continue
        if k in ("StockD", "StockV", "Stock", "L", "dual"):
            continue
        color = COLORS[k]
        x = sorted(values)
        style = (
            "--"
            if k.startswith(("A1", "old"))
            else ":"
            if k in ("D3", "FP8", "R20", "LX", "HX")
            else "-"
        )
        if k == "P15" and 10 in groups.get("P", {}):
            ax.plot(
                [10, 15],
                [groups["P"][10][metric], values[15][metric]],
                ls=":",
                color=color,
                lw=2,
            )
        for sec in x:
            v = values[sec]
            prev = values.get(sec - 5)
            if prev:
                ax.plot(
                    [sec - 5, sec],
                    [prev[metric], v[metric]],
                    color=color,
                    ls=":" if v.get("change") != prev.get("change") else style,
                    lw=2.8 if k in ("D", "H", "P") else 1.45,
                )
            ax.scatter(
                sec,
                v[metric],
                color=color,
                marker="P" if v.get("change") else shape(k),
                s=42,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
    ax.set_xlim(4.5, 15.5)
    ax.set_xticks(DUR, [f"{s} s" for s in DUR])
    ax.set_yscale("log")
    limits, ticks = (
        ((8, 1250), [10, 20, 40, 80, 160, 320, 640, 1000])
        if metric == "time_s"
        else ((0.22, 18), [0.25, 0.5, 1, 2, 4, 8, 16])
    )
    values = [r[metric] for group in groups.values() for r in group.values()]
    limits = (min(limits[0], min(values) * 0.90), max(limits[1], max(values) * 1.10))
    ax.set_ylim(*limits)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()


def table(ax, title, header, rows, x, *, count=13, fs=9.7):
    ax.set_xlim(0, 1)
    ax.set_ylim(count + 1.9, -0.8)
    ax.axis("off")
    ax.text(0.01, -0.28, title, fontsize=12, weight=650)
    ax.axhspan(0.2, 1.15, color="#e5eef1", lw=0)
    for col, v in enumerate(header):
        ax.text(
            x[col],
            0.7,
            v,
            va="center",
            color=SUB,
            weight=600,
            fontsize=fs,
            ha="left" if not col else "right",
        )
    for i, (color, label, *values) in enumerate(rows):
        y = 1.7 + i
        if i % 2:
            ax.axhspan(y - 0.49, y + 0.49, color=BG, lw=0)
        ax.plot(0.013, y, marker="s", ms=5.8, color=color)
        ax.text(x[0], y, label, va="center", fontsize=fs, ha="left")
        for pos, text in zip(x[1:], values, strict=True):
            ax.text(pos, y, text, va="center", fontsize=fs, ha="right")


def scaling():
    f = chart(
        "时长扩展  /  从 5 秒到 15 秒",
        "本轮 P02 穿窗追骑 · 原生帧数 ÷ 请求耗时。对数纵轴；虚线为历史 GB200，点线为首轮、搬运对照或配置变化。棕色 × 为外部管线，不连线。",
        15,
    )
    groups = samples()
    for i, (metric, title) in enumerate(
        [("time_s", "端到端延迟  ·  秒 ↓"), ("fps", "每秒生成帧数  ·  frame/s ↑")]
    ):
        ax = axis(f, [0.065 + 0.477 * i, 0.555, 0.397, 0.30], title)
        lines(ax, groups, metric)
    blocks = [
        (
            "本轮  ·  RBA / 8 卡及低卡数路径",
            ["D", "V", "H", "P", "P15", "R4B", "R4G", "HX", "LX", "StockD", "StockV"],
        ),
        (
            "本轮  ·  Omni / SGLang 及 A1 同场景",
            [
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
                "S4G",
                "A1M",
                "A1MF",
                "A1MD3",
            ],
        ),
        (
            "历史与外部  ·  GB200 / B300",
            [
                "A1H4",
                "A1HS",
                "oldH4",
                "oldHS",
                "oldH8",
                "R20",
                "FP8",
                "D3",
                *EXTERNAL,
            ],
        ),
    ]
    for j, (title, keys) in enumerate(blocks):
        rows = []
        for k in keys:
            if k not in groups:
                continue
            g = groups[k]
            row = next(iter(g.values()))
            label = LABEL.get(k, row["label"])
            if k.startswith("ext"):
                label = "外部 " + label.replace("SGLang", "SG")
            if k.startswith(("A1", "old", "ext")) or row["n"] == 4:
                label = f"{label} ×{row['n']}"
            values = [
                f"{g[t]['time_s']:.1f} / {g[t]['fps']:.2f}"
                + ("*" if g[t].get("change") else "")
                if t in g
                else "—"
                for t in DUR
            ]
            rows.append((COLORS.get(k, "#8c7142"), label, *values))
        table(
            f.add_axes([0.04 + j * 0.313, 0.082, 0.297, 0.405]),
            title,
            ["配置", "5 s", "10 s", "15 s"],
            rows,
            [0.037, 0.607, 0.795, 0.985],
            count=16,
            fs=9.2,
        )
    # The only like-for-like public eight-card SGLang point is denoising
    # alone. Give it its own short axis instead of fabricating an E2E series.
    public = [r for r in ROWS if r["boundary"] == "denoise_only"]
    if public:
        ax = f.add_axes([0.045, 0.102, 0.276, 0.085])
        ax.set_title("外部 · 8× B300，仅去噪", fontsize=11.5, pad=5)
        ax.set_xlim(0, max(r["time_s"] for r in public) * 1.23)
        ax.axis("off")
        for i, r in enumerate(public):
            ax.barh(i, r["time_s"], color="#786642", height=0.7)
            ax.text(
                0.6,
                i,
                f"{r['label'].split()[0]} · {r['frames']} 帧",
                color="white",
                va="center",
            )
            ax.text(r["time_s"] + 0.5, i, f"{r['time_s']:.2f} s", va="center")
    f.text(
        0.045,
        0.059,
        "每格：秒 / frame·s⁻¹，优先列同形状复测。* 为额外适配，15 s wide 为扩容实验。Stock 仅列首条，v5 请求未生效。A1 / 旧 H3 为 704p / 768p，均 24 fps。",
        fontsize=11,
    )
    finish(
        f,
        "scaling",
        "外部 B300：RBA / Omni 为 8 卡，SGLang 官方为 4 卡；计至解码，不等同含封装 E2E。左下为 RBA 团队测量，只有两条 102 帧结果可直接对照。",
    )


def efficiency(sec):
    f = chart(
        f"单卡产出与成本  /  {sec} 秒请求",
        "横轴越小，显存余量越大。圆点为本轮 8 卡，三角为本轮 4 卡，星号为双副本同发；方块 / 菱形为 GB200 历史样例，叉号仅作外部参考。",
        13,
    )
    groups = samples()
    keys = [
        k
        for k in [
            "D",
            "V",
            "H",
            "P",
            "R4B",
            "R4G",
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
            "S4G",
            "dual",
            "A1MF",
            "A1MD3",
            "A1M",
            "A1H4",
            "A1HS",
            "oldH4",
            "oldH8",
            "oldHS",
            "R20",
            "FP8",
            "D3",
            *EXTERNAL,
        ]
        if sec in groups.get(k, {}) and groups[k][sec]["peak_gib"] is not None
    ]
    records = [groups[k][sec] for k in keys]
    for i, (metric, title) in enumerate(
        [
            ("per_gpu", "每卡吞吐  ·  frame/s/GPU ↑"),
            ("cost", "卡时价格折算  ·  USD / 成片分钟 ↓"),
        ]
    ):
        ax = axis(
            f,
            [0.065 + 0.475 * i, 0.532, 0.40, 0.31],
            title,
            xlabel="单卡峰值显存  /  GiB",
        )
        eligible = [
            r for r in records if r["source"] in ("B1", "dual") and r["gpu"] == "B200-R"
        ]
        front = []
        for r in sorted(
            eligible, key=lambda v: (v["peak_gib"], v[metric] if i else -v[metric])
        ):
            if (
                not front
                or ((r[metric] - front[-1][metric]) * (1 if not i else -1)) > 0
            ):
                front.append(r)
        ax.step(
            [r["peak_gib"] for r in front],
            [r[metric] for r in front],
            where="post",
            color=TEAL,
            ls=":",
            lw=1.6,
            alpha=0.85,
        )
        for k, r in zip(keys, records, strict=True):
            ax.scatter(
                r["peak_gib"],
                r[metric],
                color=COLORS.get(k, "#887046"),
                edgecolors="white",
                linewidths=0.7,
                marker=shape(k),
                s=185 if k == "dual" else 75,
                zorder=3,
            )
        offsets = {
            "D": (14, -14),
            "P": (15, -16),
            "SU": (14, 14),
            "ON": (8, -15),
            "dual": (-32, 13),
            "A1HS": (7, 8),
            "ONS": (-24, 11),
        }
        for k, (dx, dy) in offsets.items():
            if k in keys:
                r = groups[k][sec]
                ax.annotate(
                    k,
                    (r["peak_gib"], r[metric]),
                    xytext=(dx, (-dy - 5 if i and k != "A1HS" else dy)),
                    textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "color": COLORS[k], "lw": 0.75},
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "pad": 0.8,
                        "alpha": 0.88,
                    },
                    fontsize=10,
                    weight=700,
                    color=COLORS[k],
                )
        ax.set_yscale("log")
        ax.set_xlim(45, 225)
        ax.set_ylim((0.07, 3.5) if not i else (0.6, 36))
        ax.yaxis.set_major_locator(
            FixedLocator(
                [0.1, 0.2, 0.4, 0.8, 1.6, 3.2] if not i else [1, 2, 4, 8, 16, 32]
            )
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
        ax.minorticks_off()
    for j in (0, 1):
        items = []
        for k in keys:
            r = groups[k][sec]
            if (r["source"] in ("B1", "dual")) == bool(j):
                continue
            items.append(
                (
                    COLORS.get(k, "#887046"),
                    k + " · " + r["label"],
                    str(r["n"]),
                    f"{r['peak_gib']:.1f}",
                    f"{r['per_gpu']:.3f}",
                    f"{r['cost']:.2f}",
                    f"{r['time_s']:.1f}",
                )
            )
        table(
            f.add_axes([0.042 + j * 0.473, 0.07, 0.441, 0.38]),
            "本轮 · 双副本为两条同发的总墙钟" if not j else "历史与公开对照",
            ["配置", "卡", "GiB", "帧/s/卡", "$/min", "秒"],
            items,
            [0.034, 0.50, 0.609, 0.747, 0.868, 0.989],
            count=16,
        )
    finish(
        f,
        "efficiency" if sec == 10 else f"efficiency_{sec}s",
        "示例单价 $5/GPU·h。阶梯为本机 P02 非支配点。双副本：总帧数 ÷ 两条完成墙钟，卡时按两条分摊；外部显存非 NVML，成本仅按原计时折算。",
    )


def waterfall():
    f = chart(
        "RBA 消融  /  哪些时间真的省下来了",
        "按同一条 P02 的实测耗时相减。v5 只改变负载分配；Hybrid 和 Protect 会改变输出。正值为增加，负值为节省。",
        12,
    )
    groups = samples()
    if all(10 in groups.get(k, {}) for k in ("LX", "HX")):
        a, b = groups["LX"][10], groups["HX"][10]
        f.text(
            0.045,
            0.056,
            "10 秒同搬运条件，Hybrid 减 Legacy："
            f"KV {b['kv_gib'] - a['kv_gib']:+.2f} GiB / 卡　·　"
            f"PyTorch 最大分配 {b['torch_alloc_gib'] - a['torch_alloc_gib']:+.2f} GiB　·　"
            f"NVML 峰值 {b['peak_gib'] - a['peak_gib']:+.2f} GiB　·　"
            f"E2E {b['time_s'] - a['time_s']:+.2f} s",
            color=TEAL,
            fontsize=11,
        )
    for j, t in enumerate([5, 10]):
        ax = axis(
            f, [0.065 + 0.475 * j, 0.485, 0.395, 0.352], f"{t} 秒  ·  含封装 E2E", "秒"
        )
        series = [groups[k][t] for k in ("D", "V", "H", "P")]
        start = 0
        peak = max(r["time_s"] for r in series)
        for i, r in enumerate(series):
            stop = r["time_s"]
            color = INK if not i else TEAL if stop < start else RED
            ax.bar(
                i, abs(stop - start), bottom=min(start, stop), width=0.67, color=color
            )
            text = f"{stop:.2f}" if not i else f"{stop - start:+.2f}"
            ax.text(
                i,
                max(stop, start) + peak * 0.035,
                text,
                ha="center",
                weight=700,
                color=color,
                fontsize=13,
            )
            if i:
                ax.plot(
                    [i - 0.67, i - 0.33],
                    [start, start],
                    lw=1.4,
                    color=SUB,
                    linestyle=":",
                )
            start = stop
        ax.bar(4, start, width=0.67, color=COLORS["P"])
        ax.text(
            4,
            start + peak * 0.035,
            f"{start:.2f}",
            ha="center",
            weight=700,
            color=COLORS["P"],
            fontsize=13,
        )
        ax.set_xticks(range(5), ["Dense", "+ v5", "+ Hybrid", "+ Protect", "最终"])
        ax.set_ylim(0, peak * 1.19)
        rows = []
        for k in ("D", "V", "H", "P", "L", "HX", "LX"):
            if t not in groups.get(k, {}):
                continue
            r = groups[k][t]
            rows.append(
                (
                    COLORS[k],
                    LABEL[k],
                    f"{r['time_s']:.2f}",
                    f"{r['denoise_s']:.2f}",
                    f"{r['peak_gib']:.2f}",
                    f"{r['kv_gib']:.2f}" if r["kv_gib"] else "—",
                    str(r["sparse_calls"]),
                )
            )
        table(
            f.add_axes([0.048 + 0.473 * j, 0.085, 0.43, 0.307]),
            "同样片显存与执行计数",
            ["配置", "E2E s", "去噪 s", "NVML GiB", "KV GiB", "稀疏/秩"],
            rows,
            [0.036, 0.445, 0.578, 0.744, 0.87, 0.99],
            count=7,
            fs=10.5,
        )
    finish(
        f,
        "ablation",
        "KV 是缓存张量实际字节数，不是设备峰值。stage 18 只与同名驻留对照配对；F2B2 缓存 36 层，F0B0 缓存 40 层。上游 -30.09 GiB 不是本机的先验值。",
    )


def thermal():
    """Each pair is consecutive in the same worker, or separated by other shapes."""
    f = chart(
        "同进程复测  /  从短预览到 15 秒长镜头",
        "每组第一次执行完整形状后，以同进程、同提示词、同种子再跑一遍。白点是配对首条，色条是复测；各列独立刻度。",
        11,
    )
    for i, (sec, size, desc) in enumerate(
        [
            (2, 720, "2 s · 720p"),
            (10, 540, "10 s · 540p"),
            (5, 720, "5 s · 720p"),
            (10, 720, "10 s · 720p"),
            (15, 720, "15 s · 720p"),
        ]
    ):
        left = 0.060 + 0.188 * i
        ax = axis(f, [left, 0.507, 0.153, 0.298], desc, "E2E / 秒" if i == 0 else "")
        keys = ["D", "V", "H", "P15" if sec == 15 else "P"]
        tests = [BY_ID.get(f"{g}_P02_{sec}s_{size}_repeat") for g in keys]
        top = max(
            (max(r["time_s"], BY_ID[r["repeat"]]["time_s"]) for r in tests if r),
            default=1,
        )
        rows = []
        for col, (g, r) in enumerate(zip(keys, tests, strict=True)):
            if not r:
                continue
            prime = BY_ID[r["repeat"]]
            assert prime["run"] == r["run"]
            t = r["time_s"]
            ax.bar(col, t, width=0.68, color=COLORS[g])
            ax.scatter(
                col, prime["time_s"], color="white", s=46, edgecolors=INK, zorder=3
            )
            ax.text(
                col,
                max(t, prime["time_s"]) + 0.044 * top,
                f"{t:.1f}",
                ha="center",
                fontsize=10,
            )
            rows.append(
                (
                    COLORS[g],
                    g,
                    f"{prime['time_s']:.2f}",
                    f"{t:.2f}",
                    f"{r['peak_gib']:.1f}",
                )
            )
        ax.set_ylim(0, top * 1.23)
        ax.set_xlim(-0.6, 3.6)
        ax.set_xticks(range(4), keys)
        table(
            f.add_axes([left - 0.01, 0.15, 0.177, 0.256]),
            f"{125 if size == 540 else {2: 50, 5: 126, 10: 250, 15: 378}[sec]} 帧",
            ["档", "首条 s", "复测 s", "GiB"],
            rows,
            [0.06, 0.47, 0.75, 0.978],
            count=4,
            fs=9.3,
        )
    f.text(
        0.045,
        0.105,
        "D = Dense　　V = Dense + AGY v5　　H = Hybrid S8　　P = H + Protect104　　P15 = 4,096 块宽表（非原版策略）",
        fontsize=11.2,
    )
    finish(
        f,
        "thermal",
        "540p 是模型档名，实际 896×512 @12.5；其他均为 1280×720 @25。每格为一对观测，非分位数。显存为复测期间单卡 NVML 最大值，含缓存保留。",
    )


def quality():
    f = chart(
        "复杂场景  /  与 RBA Dense 的差异和延迟",
        "小点为单条请求，圆点 5 秒、三角 10 秒。空心标记为分时长中位数，阶梯为本机同片长中位数前沿；越靠左越快。",
        13,
    )
    keys = [
        g
        for g in ("H", "P", "S4B", "O", "ON", "S", "SF", "SU", "A1MD3")
        if any(row["group"] == g for row in Q)
    ]
    fields = [
        ("psnr_db", "PSNR  ·  dB ↑"),
        ("ssim", "SSIM ↑"),
        ("lpips", "LPIPS  ·  Alex ↓"),
        ("pcm_cos", "双声道 PCM 余弦 ↑"),
        ("stft_cos", "STFT 幅度余弦 ↑"),
        ("flow", "光流  ·  px/s，无优劣方向"),
    ]
    for i, (name, title) in enumerate(fields):
        ax = axis(
            f,
            [0.06 + (i % 3) * 0.314, 0.53 - (i // 3) * 0.363, 0.266, 0.273],
            title,
            xlabel="E2E / s",
        )
        medians = defaultdict(list)
        for k in keys:
            for sec, marker in [(5, "o"), (10, "^")]:
                values = [
                    (r["time_s"], r[name])
                    for r in Q
                    if r["group"] == k
                    and r["ref_group"] == "D"
                    and r["sec"] == sec
                    and r[name] is not None
                ]
                if not values:
                    continue
                x, y = zip(*values, strict=True)
                if not k.startswith("A1") and len(x) == (8 if sec == 5 else 4):
                    medians[sec].append((median(x), median(y)))
                ax.scatter(
                    x,
                    y,
                    c=COLORS[k],
                    s=32,
                    alpha=0.57,
                    marker=marker,
                    edgecolors="none",
                )
                ax.scatter(
                    median(x),
                    median(y),
                    facecolors="none",
                    edgecolors=COLORS[k],
                    s=132,
                    lw=1.8,
                    marker=marker,
                )
        if name != "flow":
            sign = -1 if name == "lpips" else 1
            for sec, points in medians.items():
                front = []
                for xval, yval in sorted(points, key=lambda t: (t[0], -t[1] * sign)):
                    if not front or (yval - front[-1][1]) * sign > 0:
                        front.append((xval, yval))
                if len(front) > 1:
                    ax.step(
                        *zip(*front, strict=True),
                        where="post",
                        color=SUB,
                        lw=1,
                        alpha=0.65,
                        ls=":" if sec == 5 else "--",
                        zorder=1,
                    )
    f.legend(
        handles=[
            Line2D([0], [0], marker="o", lw=0, label=LABEL[k], color=COLORS[k], ms=9)
            for k in keys
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=min(5, len(keys)),
    )
    finish(
        f,
        "quality",
        "画面为全帧配对；音频不平移，截至共同样本长度。跨引擎的构图和相位差也会降低分数。光流包含主体运动、运镜与闪烁，不是动作正确率。",
    )


if __name__ == "__main__":
    scaling()
    for duration in (5, 10):
        efficiency(duration)
    waterfall()
    thermal()
    quality()
