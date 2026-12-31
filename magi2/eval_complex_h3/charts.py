"""Generate publication PNGs from the same verified table as the offline report."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from data import ROOT, UNIT_PRICE, load

INK, SUB, LINE = "#16283d", "#536478", "#dce5ec"
COL = {
    "M": "#3a4dc0",
    "MF": "#8e58ac",
    "MD3": "#bc530c",
    "H4": "#007765",
    "HF": "#147caa",
    "HS": "#b4386e",
    "H1": "#387758",
    "H2": "#29637b",
    "B300": "#96710a",
    "H200": "#576472",
    "MW": "#90611f",
}
NAME = {
    "M": "MAGI-2 BF16",
    "MF": "MAGI-2 FP8",
    "MD3": "Mixed D3 S5",
    "H4": "H3 BF16",
    "HF": "H3 MXFP8",
    "HS": "H3 SubBlock + Cache",
    "H1": "H3 U1",
    "H2": "H3 U2",
    "B300": "外部 B300",
    "H200": "外部 H200",
}
PRIMARY = ("M", "MF", "MD3", "H4", "HF", "HS")
OUT = ROOT / "charts"
fonts = {f.name for f in fm.fontManager.ttflist}
cjk = next(
    (f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "PingFang SC", "Arial Unicode MS") if f in fonts),
    None,
)
if not cjk:
    raise RuntimeError("Install a Chinese font, e.g. Noto Sans CJK SC")
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", cjk],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.edgecolor": LINE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.unicode_minus": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": "white",
    }
)


def sheet(title, subtitle, h=8):
    fig = plt.figure(figsize=(15, h))
    fig.text(0.047, 1 - 0.48 / h, title, fontsize=21, weight="bold")
    fig.text(0.048, 1 - 0.86 / h, subtitle, fontsize=12, color=SUB)
    return fig


def finish(fig, name, note):
    fig.text(0.048, 0.038, note, fontsize=10.5, color=SUB, linespacing=1.45)
    fig.savefig(OUT / f"{name}.png", dpi=168, metadata={"Software": "vchrono"})
    plt.close(fig)


def style(ax, title):
    ax.set_title(title, loc="left", pad=12, fontsize=13.5, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, linewidth=0.8)
    ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    y = [float(v) for line in ax.lines for v in line.get_ydata() if math.isfinite(v)]
    if y:
        ax.set_ylim(0, max(y) * 1.10)
    ax.tick_params(pad=8)


def curve(ax, domain, points, measure, color, marker="o", old=False, **kwargs):
    x = list(range(len(domain)))
    y = [points[v][measure] if v in points and points[v][measure] is not None else np.nan for v in domain]
    ax.plot(
        x,
        y,
        ls="--" if old else "-",
        color=color,
        lw=1.6 if old else 2.3,
        marker=marker,
        ms=9 if old else 6,
        mec=color,
        mfc="white" if old else color,
        mew=1.7,
        alpha=0.85 if old else 1.0,
        **kwargs,
    )
    ax.set_xticks(x, [str(k) for k in domain])
    ax.set_xlim(-0.18, len(x) - 0.82)


def duration(data):
    fig = sheet(
        "穿窗追骑：生成时长如何影响延迟与吞吐？",
        "同图比较 · 4 × GB200，单请求。实心实线 = 复杂镜头，空心虚线 = 历史标准样例。孤点表示没有相邻记录。",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.073, right=0.964, bottom=0.18, top=0.73, wspace=0.19)
    for ax, metric, title in zip(axes, ("time", "throughput"), ("端到端秒数", "有效帧 / 秒")):
        for source in ("historical", "new"):
            for g in PRIMARY:
                pts = {
                    p["seconds"]: p
                    for p in data["records"]
                    if p["source"] == source
                    and p["group"] == g
                    and p["target"] != 540
                    and (source != "new" or "scaling" in p["purposes"])
                }
                curve(ax, [5, 10, 15], pts, metric, COL[g], old=source == "historical")
            preview = {
                p["seconds"]: p for p in data["records"] if p["source"] == source and p["target"] == 540
            }
            curve(ax, [5, 10, 15], preview, metric, SUB, marker="D", old=source == "historical")
        ax.set_xlabel("请求时长（秒）", labelpad=10)
        style(ax, title)
    handles = [Line2D([], [], color=COL[g], marker="o", lw=2, label=NAME[g]) for g in PRIMARY]
    handles.append(Line2D([], [], color=SUB, marker="D", ls="none", label="540p 预览"))
    fig.legend(handles=handles, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 0.865), columnspacing=1.25)
    h = next(
        (
            p["shape"]
            for p in data["records"]
            if p["source"] == "new" and p["group"] == "H4" and p["target"] == 720
        ),
        "未测",
    )
    finish(
        fig,
        "duration",
        f"MAGI-2 1280×720 @ 25；H3 本轮 {h}，历史 1344×768 @ 24。均保留原生帧数。夜市 BF16 不含封装，未拼入标准曲线。\n"
        "菱形：Mixed + S5 预览，原生 896×512 @ 12.5，本轮 Sol 因短序列回退。两点几乎重叠。",
    )


def scaling(data):
    fig = sheet(
        "单卡到多卡：耗时、吞吐与计时段资源",
        "同一穿窗场景；历史 8 卡只在 5 秒处有记录。MAGI-2 仅有本轮 4 卡点。公开 10 秒数据为独立标记，不连接为扩展曲线。",
        10.1,
    )
    axes = fig.subplots(2, 3).ravel()
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.135, top=0.77, wspace=0.25, hspace=0.48)
    groups = [
        ("H3 · 5 秒", COL["HF"], "o"),
        ("H3 · 10 秒", COL["H4"], "o"),
        ("H3 · 15 秒", COL["HS"], "o"),
        ("H3 历史 · 5 秒", COL["HF"], "o"),
        ("MAGI-2 BF16 · 10 秒", COL["M"], "s"),
        ("MAGI-2 Mixed · 10 秒", COL["MD3"], "s"),
        ("外部 B300 · BF16", COL["B300"], "D"),
        ("外部 H200 · BF16", COL["H200"], "D"),
    ]
    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker=m,
            ms=7,
            label=l,
            ls="--" if i == 3 else "-" if i < 3 else "none",
            mfc="white" if i == 3 or i >= 6 else c,
            mew=1.6,
        )
        for i, (l, c, m) in enumerate(groups)
    ]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.896), columnspacing=2.4)
    domain = [1, 2, 4, 8]
    for ax, metric, title in zip(
        axes,
        ("time", "throughput", "per_gpu", "peak", "power", "cost"),
        (
            "耗时 · s",
            "有效吞吐 · 帧/s",
            "每卡吞吐 · 帧/s/GPU",
            "单卡峰值 · GiB",
            "单卡平均功耗 · W",
            "成本 · USD / 视频分钟",
        ),
    ):
        for i in (3, 0, 1, 2):
            seconds = (5, 10, 15, 5)[i]
            rows = {
                p["n"]: p
                for p in data["records"]
                if p["group"] in ("H1", "H2", "H4", "H8")
                and p["source"] == ("historical" if i == 3 else "new")
                and p["seconds"] == seconds
                and (i == 3 or "scaling" in p["purposes"])
            }
            curve(ax, domain, rows, metric, groups[i][1], old=i == 3)
        for p in data["records"]:
            if p[metric] is None or p["seconds"] != 10:
                continue
            ext = p["source"] == "external"
            if not ext and not (
                p["source"] == "new" and p["group"] in ("M", "MD3") and "scaling" in p["purposes"]
            ):
                continue
            c = COL[p["group"]]
            ax.plot(
                domain.index(p["n"]),
                p[metric],
                "D" if ext else "s",
                ms=8,
                mew=1.7,
                mfc="none" if ext else c,
                mec=c,
            )
        style(ax, title)
        ax.set_xticklabels(["1×", "2×", "4×", "8×"])
    finish(
        fig,
        "cards",
        f"外部：SGLang 4× B300、4/8× H200；vLLM-Omni 8× B300，均不含 MP4，显存为 PyTorch 分配峰值，功耗未报告。\n本轮和历史用 NVML 计时段峰值。所有硬件统一按 ${UNIT_PRICE}/GPU·h 折算，仅作相同价格下的算力比较。",
    )


def economics(data):
    rows = [
        p
        for p in data["records"]
        if p["source"] == "new" and "scaling" in p["purposes"] and p["seconds"] == 10
    ]
    rows.sort(key=lambda r: r["time"])
    fig = sheet(
        "生成 10 秒：速度、显存和成本并不总是同向",
        "穿窗追骑 · 统一单价试算，未把预热或空闲时间计入单请求成本。三列从快到慢使用相同的行序。",
        7.4,
    )
    axs = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(top=0.77, bottom=0.14, left=0.20, right=0.975, wspace=0.1)
    for i, (ax, key, ttl) in enumerate(
        zip(axs, ("time", "peak", "cost"), ("请求耗时 · s", "计时峰值 · GiB/卡", "USD / 视频分钟"))
    ):
        vals = [r[key] for r in rows]
        ax.set_title(ttl, loc="left", fontsize=14, pad=15, weight="bold")
        ax.barh(range(len(rows)), vals, height=0.55, color=[COL[r["group"]] for r in rows])
        ax.set_yticks(range(len(rows)), [f"{NAME[r['group']]}   {r['n']}×" for r in rows])
        ax.set_xticks([])
        ax.set_xlim(0, max(vals) * 1.29)
        ax.tick_params(pad=14)
        ax.spines["bottom"].set_visible(False)
        for j, v in enumerate(vals):
            ax.text(v + max(vals) * 0.025, j, f"{v:.2f}", ha="left", va="center", fontsize=11)
    axs[0].invert_yaxis()
    finish(
        fig,
        "cost",
        f"单价 ${UNIT_PRICE}/GPU·h。成本 = 单价 × GPU 数 × 耗时（秒）/ (60 × 请求时长)。仅含 GPU 时间，不是实际账单。",
    )


def heatmap(data):
    fig = sheet(
        "加速后的输出离各自 BF16 有多远？",
        "12 个场景 · 5 秒。每列按完整视频计算；越深表示越相近。每个指标独立色阶。多引擎、随机轨迹与编码的差异都可能改变数值。",
        8.9,
    )
    axes = fig.subplots(1, 4, sharey=True)
    fig.subplots_adjust(left=0.186, right=0.963, bottom=0.145, top=0.78, wspace=0.13)
    cmap = LinearSegmentedColormap.from_list("water", ["#f1f4f7", "#abdcd2", "#459c99", "#064f56"])
    names = [g["scene"] + "   " + g["title"] for g in data["goals"]]
    for ax, metric, title in zip(
        axes, ("psnr_db", "ssim", "pcm_cos", "stft_cos"), ("PSNR · dB", "SSIM", "PCM 余弦", "STFT 余弦")
    ):
        matrix = np.full((12, 3), np.nan)
        for i, goal in enumerate(data["goals"]):
            for k, g in enumerate(("MD3", "MW", "HS")):
                item = data["quality"].get(f"{g}_{goal['scene']}_5s_720")
                if item and item["relative"]:
                    matrix[i, k] = item["relative"][metric]
        ax.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_xticks([0, 1, 2], ["Mixed", "W4A4", "H3 加速"])
        ax.set_yticks(range(12), names)
        ax.tick_params(pad=8)
        ax.set_title(title, fontsize=14, weight="bold", pad=14)
        ax.spines["bottom"].set_visible(False)
        for i, row in enumerate(matrix):
            for k, v in enumerate(row):
                label = "—" if not np.isfinite(v) else f"{v:.1f}" if metric == "psnr_db" else f"{v:.3f}"
                ax.text(
                    k,
                    i,
                    label,
                    ha="center",
                    va="center",
                    color="white" if ax.images[0].norm(v) > 0.62 else INK,
                    fontsize=11,
                )
    finish(
        fig,
        "degradation",
        "Mixed = MAGI-2 NVFP4 Mixed + Sol D3 + S5；W4A4 = MAGI-2 W4A4 + S5；H3 加速 = SubBlock 0.75 + Cache-DiT。\n列间不是审美排名；PCM 对相位极敏感。判读需结合画面、频谱与目标事件。",
    )


def sweep(data):
    order = ["MF", "MN", "MS", "MW", "MD2", "MD3", "MD4", "MD3S4", "MD3S6"]
    labels = ["FP8", "Mixed", "Mixed S5", "W4A4 S5", "D2 S5", "D3 S5", "D4 S5", "D3 S4", "D3 S6"]
    fig = sheet(
        "10 秒退化边界：高速运动和双人对白",
        "虚线为事先设置的复核阈值。D2 / D3 / D4 固定 S5，S4 / S5 / S6 固定 D3。所有质量指标均对本场景 MAGI-2 BF16。",
        8,
    )
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.128, right=0.965, top=0.73, bottom=0.13, wspace=0.15)
    for ax, metric, title, limit in zip(
        axes, ("time", "ssim", "stft_cos"), ("耗时 · s", "SSIM", "STFT 余弦"), (None, 0.72, 0.80)
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=10)
        ax.set_yticks(range(len(order)), labels)
        if limit:
            ax.axvline(limit, ls="--", color=SUB, alpha=0.65)
        for y in [3.5, 6.5]:
            ax.axhline(y, color=LINE)
        ax.tick_params(pad=7)
        ax.grid(axis="x", color=LINE)
        for n, scene in enumerate(("P02", "P10")):
            vals = []
            for g in order:
                key = f"{g}_{scene}_10s_720"
                q = data["quality"].get(key, {}).get("relative") or {}
                vals.append(
                    next((r["time"] for r in data["records"] if r["id"] == key), np.nan)
                    if metric == "time"
                    else q.get(metric, np.nan)
                )
            ax.scatter(
                vals,
                np.arange(len(vals)) + (n - 0.5) * 0.28,
                s=65,
                marker=["o", "s"][n],
                color=[COL["M"], COL["MD3"]][n],
                label=["P02 穿窗追骑", "P10 双人中文卡点"][n],
                zorder=3,
            )
        ax.margins(x=0.09)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper left", bbox_to_anchor=(0.041, 0.87))
    finish(
        fig,
        "sweep",
        "前四行使用 FA；D、S 扫描使用 NVFP4 Mixed + Sol，τ=1。一次测量不能证明参数有单调效应。",
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = load(ROOT / "data.json")
    duration(data)
    scaling(data)
    economics(data)
    heatmap(data)
    sweep(data)
    if "summary" in data["analysis"]:
        from inspection_plots import inspections, timing

        inspections(data, sheet, finish, COL)
        if "landmarks" in data["analysis"] and "speech" in data["analysis"]:
            timing(data, sheet, finish, COL)
