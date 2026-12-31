"""Print-size evidence charts. Each marker is an observed request, never a fitted sample."""

import math
from statistics import median

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import fontManager
from matplotlib.ticker import ScalarFormatter

from records import HERE, load

INK, SUB, RULE = "#14273f", "#475c70", "#d9e1e7"
TEAL, ROSE, BLUE, GOLD, NAVY = "#007b69", "#b7415a", "#2759bf", "#ac6208", "#284059"
FONT = next(
    (
        name
        for name in [
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "PingFang SC",
            "Arial Unicode MS",
        ]
        if name in {f.name for f in fontManager.ttflist}
    ),
    "DejaVu Sans",
)
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", FONT],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": RULE,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.unicode_minus": False,
        "axes.axisbelow": True,
        "grid.color": RULE,
        "grid.alpha": 0.8,
        "grid.linewidth": 0.75,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": "white",
    }
)
OUTPUT = HERE / "charts"
COLORS = {
    "B": NAVY,
    "T": "#006b88",
    "W": "#0094b0",
    "F": "#446a99",
    "Z": "#738293",
    "S80": "#2b6cb4",
    "S90": TEAL,
    "S95": ROSE,
    "G": "#6745b1",
    "D": "#573889",
    "V": "#775083",
    "P": "#8d4caa",
    "H": "#b55089",
    "R4B": "#a578d2",
    "SF": "#bd541d",
    "SU": "#de8033",
    "S4B": "#986620",
    "O": "#5c605f",
    "ON": "#827669",
    "HS": "#b12736",
    "H4": "#c6606f",
    "HF": "#a93663",
    "MF": "#4d698b",
    "FP8": "#375869",
    "D3": "#538887",
    "R20": "#596370",
    "MD3": "#527279",
    "M": "#354e5b",
}
CONTROL = ["B", "F", "T", "W", "Z", "S80", "S90", "S95", "G"]
SUBSET = ["P02", "P03", "P04", "P05", "P07", "P08", "P09", "P10"]


def page(title, subtitle, size=(16, 9)):
    fig = plt.figure(figsize=size)
    fig.text(0.047, 0.956, title, fontsize=22, weight="bold", va="top")
    fig.text(0.047, 0.896, subtitle, fontsize=11.6, color=SUB, va="top")
    return fig


def finish(fig, name, note):
    OUTPUT.mkdir(exist_ok=True)
    fig.text(0.047, 0.038, note, color=SUB, fontsize=10.3, va="bottom")
    fig.savefig(OUTPUT / (name + ".png"), dpi=180, metadata={"Software": "MAGI-2 B2"})
    plt.close(fig)


def group(r):
    return "P" if r["group"] == "P15" else r["group"]


def index(data):
    result = {}
    for row in data["comparisons"]:
        if row["target"] != 720 or row["sec"] not in (5, 10, 15):
            continue
        key = group(row), row["n"]
        assert row["sec"] not in result.setdefault(key, {})
        result[key][row["sec"]] = row
    return result


def label(row):
    return ("LX · " if row["source"] == "B2" else "") + row["label"]


def duration(data):
    src = index(data)
    groups = [(g, 8) for g in CONTROL + ["D", "V", "H", "P", "SF", "SU", "O", "ON"]]
    groups += [
        (g, 4)
        for g in [
            "F",
            "T",
            "S80",
            "S90",
            "S95",
            "R4B",
            "S4B",
            "FP8",
            "D3",
            "R20",
            "M",
            "MF",
            "MD3",
            "H4",
            "HF",
            "HS",
        ]
    ]
    selected = [(key, src[key]) for key in groups if key in src]
    assert set(src) == {key for key, _ in selected}, "missing measured curve"
    fig = page(
        "同一组时长点，不同引擎的等待时间",
        "纵轴为端到端秒数（对数刻度，低为快）。实线 8 卡；虚线 4 卡。右表为逐点实测，空缺不外推。",
        (17, 13),
    )
    ax = fig.add_axes([0.069, 0.127, 0.41, 0.701])
    ax.set_yscale("log")
    ax.set_ylabel("请求到完成 MP4  /  秒", labelpad=10)
    ax.set_xticks([5, 10, 15], ["5 秒", "10 秒", "15 秒"])
    ax.set_xlim(4.65, 15.35)
    ax.tick_params(pad=10)
    ax.grid(axis="y", which="major")
    ax.grid(axis="y", which="minor", alpha=0.26)
    side = fig.add_axes([0.515, 0.112, 0.451, 0.739])
    side.set_xlim(0, 1)
    side.set_ylim(len(selected) + 0.6, -1.1)
    side.axis("off")
    cols = [0.62, 0.80, 0.98]
    for x, text in zip([0.082, *cols], ["模型 / 档位", "5s", "10s", "15s"]):
        side.text(
            x,
            -0.48,
            text,
            fontsize=11,
            ha="left" if x < 0.2 else "right",
            color=SUB,
            weight=600,
        )
    values = []
    for pos, ((g, n), points) in enumerate(selected):
        r = next(iter(points.values()))
        color = COLORS[g]
        style = "-" if n == 8 else "--"
        marker = {"B2": "o", "B1": "s", "first": "D", "A1": "^"}[r["source"]]
        t = sorted(points)
        y = [points[k]["time_s"] for k in t]
        values.extend(y)
        ax.plot(
            t,
            y,
            color=color,
            linestyle=style,
            lw=2.15 if r["source"] == "B2" else 1.45,
            marker=marker,
            ms=7,
            mec="white",
            mew=0.7,
            alpha=0.93 if n == 8 else 0.79,
        )
        if pos % 2 == 0:
            side.axhspan(pos + 0.04, pos + 0.98, color="#f1f6f8")
        side.plot([0.009, 0.064], [pos + 0.5] * 2, ls=style, lw=2, color=color)
        side.plot(0.037, pos + 0.5, marker=marker, color=color, ms=5)
        side.text(0.082, pos + 0.5, f"{n}×  {label(r)}", fontsize=9.8, va="center")
        for x, sec in zip(cols, (5, 10, 15)):
            value = f"{points[sec]['time_s']:.2f}" if sec in points else "—"
            side.text(
                x,
                pos + 0.5,
                value,
                va="center",
                ha="right",
                fontsize=10.1,
                color=color if sec in points else SUB,
            )
    ticks = [
        10 * 2**i
        for i in range(-3, 10)
        if min(values) * 0.74 < 10 * 2**i < max(values) * 1.3
    ]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(min(values) * 0.79, max(values) * 1.22)
    finish(
        fig,
        "duration",
        "圆形 LX = LightX2V 移植；方形 B1 同机，均为 P02 热复测。三角 A1 为 GB200 单次；菱形首轮用不同文本。H3 为 704p / 24 fps。Protect 15s 使用宽表。",
    )


def cost_chart(data):
    rows = sorted(
        [v[10] for (_, n), v in index(data).items() if n == 8 and 10 in v],
        key=lambda r: r["time_s"],
    )
    fig = page(
        "10 秒穿窗：延迟、单卡峰值和生成成本",
        "8 卡、同节点、单请求热复测。三列保持相同顺序；峰值包含 PyTorch 保留显存。",
        (16, 9.8),
    )
    for i, (field, heading, left, width) in enumerate(
        [
            ("time_s", "端到端  /  s", 0.254, 0.244),
            ("peak_gib", "最忙卡  /  GiB", 0.527, 0.193),
            ("cost", "USD / 视频分钟", 0.757, 0.208),
        ]
    ):
        ax = fig.add_axes([left, 0.123, width, 0.66])
        values = [r[field] for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, values, height=0.53, color=[COLORS[group(r)] for r in rows])
        ax.set_xlim(0, max(values) * 1.32)
        ax.set_ylim(len(rows) - 0.38, -0.62)
        ax.set_yticks(y, [label(r) for r in rows] if not i else [])
        ax.tick_params(axis="y", labelsize=10.5, pad=9)
        ax.set_xticks([])
        ax.set_title(heading, loc="left", size=12, pad=12, weight=600)
        ax.spines["bottom"].set_visible(False)
        for p, val in enumerate(values):
            ax.text(
                val + max(values) * 0.025, p, f"{val:.2f}", va="center", fontsize=10.3
            )
    finish(
        fig,
        "resources",
        "按 5 USD / GPU·h 试算，成本 = 单价 × 卡数 × 耗时 / (60 × 请求秒数)，非云报价。服务与本地封装边界略有差异。",
    )


def sparsity(data):
    pts = index(data)
    groups = ["T", "S80", "S90", "S95"]
    metric = {r["id"]: r for r in data["quality"]}
    fig = page(
        "保留更少的 KV 块，画面和音频各变了多少？",
        "P02 · 8 卡 FP8。0% 是不选块的 Dense Sage2，15 秒缺该点。速度用热复测，画质用首次生成对同长度 BF16 FA4。",
    )
    for j, (key, title) in enumerate(
        [
            ("time_s", "端到端  /  s"),
            ("step_s", "单步  /  s"),
            ("lpips", "LPIPS  /  低为近"),
            ("ssim", "SSIM  /  高为近"),
            ("pcm_cos", "PCM 余弦"),
            ("stft_cos", "STFT 幅度余弦"),
        ]
    ):
        ax = fig.add_axes(
            [0.07 + 0.319 * (j % 3), 0.558 - 0.414 * (j // 3), 0.256, 0.211]
        )
        for seconds, color in zip((5, 10, 15), (BLUE, TEAL, ROSE)):
            points = [pts.get((g, 8), {}).get(seconds) for g in groups]

            def value(row, field=key, speed=j < 2):
                if not row:
                    return math.nan
                if speed:
                    return row[field]
                return metric.get(row["id"].removesuffix("_repeat"), {}).get(
                    field, math.nan
                )

            values = [value(r) for r in points]
            ax.plot(
                range(4),
                values,
                marker="o",
                markersize=6,
                lw=2,
                label=f"{seconds} 秒",
                color=color,
            )
        ax.grid(axis="y")
        ax.set_xticks(range(4), ["0% Dense", "80%", "90%", "95%"])
        ax.tick_params(pad=6)
        ax.set_title(title, loc="left", fontsize=12.2, weight=600, pad=10)
        if not j:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper right",
                bbox_to_anchor=(0.967, 0.975),
                ncol=3,
                frameon=False,
            )
    finish(
        fig,
        "sparsity",
        "横轴是离散的稀疏率档位，非等间距数轴。单步为同步去噪 / 16；块保留比例不等于 FLOPs 比例。余弦衡量相似，不代表口型同步。",
    )


def pareto(data):
    fig = page(
        "速度与保真：把同一批八条难例放在一起",
        "5 秒 P02 / 03 / 04 / 05 / 07 / 08 / 09 / 10，逐片对应实测值的中位数。横轴含封装；纵轴向上更优。",
    )
    tags = ["B", "T", "S80", "S90", "S95", "G", "P", "SF", "H4", "HS"]
    labels = {
        "B": "LX BF16",
        "T": "LX Dense",
        "S80": "LX 80%",
        "S90": "LX 90%",
        "S95": "LX 95%",
        "P": "Protect104",
        "SF": "D3+S5",
        "G": "Progressive",
        "H4": "H3 BF16",
        "HS": "H3 SubBlock",
    }
    for j, (field, title) in enumerate(
        [
            ("lpips", "相对各模型 BF16 的 LPIPS  ↓"),
            ("flicker_pct", "光流补偿残差过阈值的帧间比例  /  % ↓"),
        ]
    ):
        ax = fig.add_axes([0.075 + j * 0.491, 0.175, 0.374, 0.59])
        coords = []
        for tag in tags:
            group_rows = [
                r
                for r in data["quality"]
                if r["main"]
                and r["group"] == tag
                and r["seconds"] == 5
                and r["scene"] in SUBSET
            ]
            if len(group_rows) != len(SUBSET) or (not j and tag in ("B", "H4")):
                continue
            x = median(r["time_s"] for r in group_rows)
            y = median(r[field] for r in group_rows)
            coords.append((x, y, tag))
        ax.grid()
        ax.set_title(title, loc="left", pad=13, fontsize=12.5, weight=600)
        ax.set_xlabel("端到端时间  /  s   （低为快）", labelpad=10)
        ax.invert_yaxis()
        for x, y, tag in coords:
            marker = "^" if tag in ("H4", "HS") else "s" if tag in ("P", "SF") else "o"
            ax.scatter(
                x,
                y,
                c=COLORS[tag],
                marker=marker,
                s=96,
                edgecolor="white",
                linewidth=1.1,
                zorder=4,
            )
        ax.margins(x=0.23, y=0.21)
        fig.canvas.draw()
        occupied = []
        for x, y, tag in sorted(coords, key=lambda p: p[1]):
            color = COLORS[tag]
            px, py = ax.transData.transform((x, y))
            side = -1 if px > ax.bbox.x0 + 0.72 * ax.bbox.width else 1
            for dx, dy in [(10 * side, n) for n in (6, -12, 23, -28, 41, -45, 58, -62)]:
                a = px + dx * fig.dpi / 72
                b = py + dy * fig.dpi / 72
                span = 8 * len(labels[tag])
                box = (
                    a if side == 1 else a - span,
                    b - 9,
                    a + span if side == 1 else a,
                    b + 9,
                )
                if (
                    b < ax.bbox.y0 + 8
                    or b > ax.bbox.y1 - 8
                    or any(
                        box[2] > u and box[0] < w and box[3] > v and box[1] < z
                        for u, v, w, z in occupied
                    )
                ):
                    continue
                break
            occupied.append(box)
            ax.annotate(
                labels[tag],
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                color=color,
                size=10,
                va="center",
                ha="left" if side == 1 else "right",
                arrowprops={"arrowstyle": "-", "lw": 0.7, "color": color, "shrinkB": 4},
            )
    finish(
        fig,
        "quality_speed",
        "圆 = LX，方 = B1，三角 = 4× GB200 H3。左图 MAGI 共用 LX BF16，H3 对 H3 BF16，不作跨模型绝对排名。右图全用同一残差阈值，遮挡和高速运动也会触发。",
    )


def heatmap(data):
    tags = ["B", "T", "S80", "S90", "S95"]
    labels = ["BF16", "Dense", "80%", "90%", "95%"]
    q = {
        (r["group"], r["scene"]): r
        for r in data["quality"]
        if r["main"] and r["seconds"] == 5
    }
    scenes = [f"P{i:02}" for i in range(1, 13)]
    titles = [
        "环绕",
        "穿窗",
        "逆变焦",
        "交叉",
        "碎杯",
        "雨幕",
        "文字",
        "钢琴",
        "英语",
        "普通话",
        "热气球",
        "快艇",
    ]
    fig = page(
        "12 条五秒片：变化集中在哪些镜头？",
        "同一行是相同输入。Dense = FP8 Dense Sage2；后三列为目标稀疏率。各小图按自己的数值范围着色，深色仅表示数值更高。",
        (17, 9.8),
    )
    for j, (field, title, places, color) in enumerate(
        [
            ("lpips", "相对 BF16 的 LPIPS", 3, BLUE),
            ("mean_flow_px_s", "光流  /  px·s⁻¹", 0, TEAL),
            ("flicker_pct", "补偿残差超阈  /  %", 1, ROSE),
        ]
    ):
        ax = fig.add_axes([0.114 + 0.295 * j, 0.123, 0.266, 0.64])
        rows = [[q[g, s][field] for g in tags] for s in scenes]
        scale = max((x or 0) for row in rows for x in row)
        cmap = mpl.colors.LinearSegmentedColormap.from_list("ramp", ["#f2f6fa", color])
        ax.set_xlim(0, 5)
        ax.set_ylim(12, 0)
        for i, row in enumerate(rows):
            for k, x in enumerate(row):
                weight = (x or 0) / scale
                ax.add_patch(
                    plt.Rectangle((k, i), 1, 1, color=cmap(weight), linewidth=0)
                )
                ax.text(
                    k + 0.5,
                    i + 0.5,
                    "—" if x is None else f"{x:.{places}f}",
                    ha="center",
                    va="center",
                    color="white" if weight > 0.65 else INK,
                    size=10.5,
                )
        ax.set_yticks(
            np.arange(12) + 0.5,
            [f"{k}  {v}" for k, v in zip(scenes, titles)] if not j else [],
        )
        ax.set_xticks(np.arange(5) + 0.5, labels)
        ax.xaxis.tick_top()
        ax.tick_params(pad=8, labelsize=10.5)
        ax.set_title(title, fontsize=13, weight=600, pad=14)
        for edge in ax.spines.values():
            edge.set_visible(False)
    finish(
        fig,
        "panel",
        "LPIPS 为逐帧 Alex v0.1 均值。光流按 1280 像素宽折算。遮挡、飞溅和大位移会增加运动补偿残差；低残差也可能意味着运动不足。",
    )


if __name__ == "__main__":
    dataset = load(HERE / "data.json")
    for draw in (duration, cost_chart, sparsity, pareto, heatmap):
        draw(dataset)
