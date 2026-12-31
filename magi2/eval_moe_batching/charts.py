"""Offline figures. Dots are measured; roofline and linear guides are explicitly labeled."""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch

from baselines import rows
from check_env import HERE
from roofline import RIDGE, predict
from run import load

NAVY, TEAL, ORANGE, BLUE, PURPLE, RED, GREY = (
    "#102940",
    "#007e77",
    "#cb641f",
    "#2661ad",
    "#7654a0",
    "#ba4359",
    "#52687c",
)
GRID = "#dce5ec"
COLORS = [BLUE, "#7eacd6", ORANGE, TEAL, "#a4b4c4"]
OUT = HERE / "charts"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [
            "DejaVu Sans",
            next(
                f
                for f in ("PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Heiti SC")
                if f in FONTS
            ),
        ],
        "text.parse_math": False,
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": GREY,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "text.color": NAVY,
        "legend.frameon": False,
    }
)


def panel(title, sub, *, nrows=1, ncols=1, height=6, width=13.6, left=0.08, bottom=1.05):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(
        left=left, right=0.975, top=1 - 1.36 / height, bottom=bottom / height, hspace=0.58, wspace=0.26
    )
    fig.text(0.035, 1 - 0.38 / height, title, fontsize=19, fontweight="bold", va="center")
    fig.text(0.035, 1 - 0.79 / height, sub, fontsize=11, color=GREY, va="center")
    return fig, axes.flatten()


def finish(fig, name, caption):
    fig.text(0.035, 0.27 / fig.get_figheight(), caption, color=GREY, fontsize=9.3)
    fig.savefig(OUT / (name + ".png"), dpi=205, facecolor="white", bbox_inches="tight", pad_inches=0.23)
    plt.close(fig)


def desc(r):
    return f"{r['res']}p · {r['seconds']}s"


def mode(r):
    return (
        ("Sol D3" if r["sol"] else "FA4") + (" + S5" if r["s5"] else "") + (" · lean" if r["kv"] else "")
    )


def hardware(r):
    return "Mixed" if r["precision"] == "mixed" else "FP8"


def label(r):
    return f"{hardware(r)}   {desc(r)}   {mode(r)}   B{r['b']}"


def recipe(r):
    return (r["res"], r["seconds"], r["precision"])


def style(r):
    return (
        PURPLE if r["kv"] else ORANGE if r["sol"] else BLUE,
        "s" if r["kv"] else "^" if r["s5"] else "o",
    )


def operators(data, note):
    batch = sorted(data, key=lambda r: (recipe(r), r["sol"], r["s5"], r["b"]))
    if len(batch) > 10:
        batch = [r for r in batch if r["b"] == 1 and not r["s5"]]
    fig, (ax,) = panel(
        "去噪一步的时间花在哪里？",
        "4 × GB200    /    SP4 = EP4    /    16 步均值    /    " + note,
        height=max(5.3, 2.7 + 0.54 * len(batch)),
        left=0.285,
        bottom=1.18,
    )
    parts = [
        ("Attention + QKV/Out", lambda x: x["attn_ms"]),
        ("Ulysses", lambda x: x["ulysses_ms"]),
        ("Router + EP", lambda x: x["router_ms"] + x["ep_ms"]),
        ("Routed experts", lambda x: x["moe_ms"]),
        ("Dense / mHC / 其他", lambda x: x["other_ms"] + x["aux_ms"]),
    ]
    for i, x in enumerate(batch):
        left = 0
        for k, (_, f) in enumerate(parts):
            val = 100 * f(x) / x["step_ms"]
            ax.barh(i, val, left=left, color=COLORS[k], height=0.66)
            if val > 4.7:
                ax.text(
                    left + val / 2,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    color="white" if k in (0, 2, 3) else NAVY,
                )
            left += val
        ax.text(101, i, f"{x['step_ms'] / 1000:.3f} s", va="center", weight="bold")
    ax.set(yticks=range(len(batch)), yticklabels=[label(x) for x in batch], xlim=(0, 113))
    ax.invert_yaxis()
    ax.set_xticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    ax.grid(axis="y", visible=False)
    fig.legend(
        handles=[Patch(color=c, label=k) for c, (k, _) in zip(COLORS, parts)],
        loc="lower center",
        bbox_to_anchor=(0.51, 0.47 / fig.get_figheight()),
        ncol=5,
        fontsize=10,
    )
    finish(
        fig,
        "01-step",
        "逐步取耗时最长的 rank。通信计暴露时间；共享分支重叠部分归入其他。Routed 包含排布、量化与合并，纯 GEMM 另列。",
    )


def distribution(profiles):
    keys = sorted(profiles)
    fig, axes = panel(
        "专家拿到的 token 并不平均",
        "真实第 5 次 Euler 更新    /    每配置 4 卡 × 36 层 × 1,024 专家    /    排除 SP 填充",
        ncols=2,
        height=6.65,
        bottom=1.82,
    )
    bins = np.arange(0, 19, 0.35)
    main = profiles[keys[0]]["4"]
    for i, key in enumerate(keys):
        info = profiles[key]["4"]
        data = []
        for rank in range(4):
            with np.load(HERE / info["source"] / f"counts-4-r{rank}.npz") as f:
                data.append(f["video"] + f["nonvideo"])
        x = np.stack(data).flatten()
        c = (BLUE, TEAL, ORANGE, PURPLE, RED, "#71894c")[i // 2 % 6]
        if len(keys) == 1:
            c = TEAL
        ls = "--" if key.endswith("sol") else "-"
        y = np.log2(x + 1)
        hist, _ = np.histogram(y, bins=bins)
        axes[0].stairs(hist / len(x) * 100, bins, color=c, lw=1.6, ls=ls, label=key.replace("_", " "))
        if i == 0:
            axes[0].stairs(hist / len(x) * 100, bins, color=c, fill=True, alpha=0.09)
        ordered, counts = np.unique(y, return_counts=True)
        axes[1].step(ordered, counts.cumsum() * 100 / len(x), where="post", c=c, ls=ls, lw=1.8)
    for a in axes:
        for fmt, c, ls in [("bf16", GREY, "--"), ("fp8", GREY, ":"), ("w4a4", RED, "-")]:
            a.axvline(np.log2(1 + RIDGE[fmt]), color=c, lw=1.2, ls=ls)
        ticks = [0, 8, 32, 128, 512, 2048, 8192, 32768, 131072]
        a.set_xticks(
            np.log2(np.array(ticks) + 1), ["0", "8", "32", "128", "512", "2k", "8k", "32k", "128k"]
        )
        a.set_xlim(-0.18, 18)
        a.set_xlabel("tokens / expert    ·    log₂(1+M)")
    axes[0].set_ylabel("专家占比  /  %")
    axes[1].set_ylabel("累计占比  /  %")
    axes[1].set_ylim(-0.6, 101)
    if len(keys) == 1:
        x = main["all"]
        axes[1].text(
            0.04,
            0.9,
            f"P50  {x['p50']:,}\nP99  {x['p99']:,}\nMax  {x['max']:,}",
            transform=axes[1].transAxes,
            ha="left",
            va="top",
            linespacing=1.6,
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.52, 0.088),
        ncol=min(4, len(keys)),
        fontsize=8.7,
    )
    finish(
        fig,
        "02-experts",
        "只计权重流量的理论拐点：灰色 BF16 312.5 / FP8 314.3（近乎重合），红色 NVFP4 351.6。低于阈值不等于测到 HBM 饱和。",
    )


def grouped(data):
    result = defaultdict(lambda: defaultdict(list))
    for r in sorted(data, key=lambda x: (recipe(x), x["sol"], x["s5"], x["b"])):
        result[recipe(r)][mode(r)].append(r)
    return list(result.items())


def ratios(data, profiles, note):
    panels = grouped([x for x in data if not x["s5"] and "moe_ratio" in x])
    short = len(panels) == 1
    ncols = 2 if short else min(3, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = panel(
        "共享路由使专家计算快了多少？",
        "同精度、同分辨率、同注意力，Cache Off    /    " + note,
        ncols=ncols,
        nrows=nrows,
        height=3.75 * nrows + 2.75,
        bottom=1.36,
    )
    for i, (key, configs) in enumerate(panels):
        a = axes[i]
        a.plot([1, 8], [1, 8], ls="--", color=GREY, lw=1, label="线性 y=B")
        for name, values in configs.items():
            r = values[0]
            xs = [x["b"] for x in values]
            marker = "s" if r["sol"] else "o"
            for metric, color, suffix in [("moe_ratio", TEAL, "MoE"), ("attn_ratio", ORANGE, "Attn")]:
                ys = [x[metric] for x in values]
                a.plot(
                    xs,
                    ys,
                    c=color,
                    marker=marker,
                    ls="--" if r["sol"] else "-",
                    label=f"{name} {suffix}",
                    lw=1.7,
                )
                if short:
                    aa = axes[1]
                    aa.plot(xs, [b / y for b, y in zip(xs, ys)], c=color, marker=marker, label=suffix)
                    for b, y in zip(xs[1:], ys[1:]):
                        aa.annotate(
                            f"{b / y:.3f}×",
                            (b, b / y),
                            xytext=(0, 10 if metric == "moe_ratio" else -16),
                            ha="center",
                            textcoords="offset points",
                            color=color,
                        )
            tag = r["group"].removesuffix("_off")
            if tag in profiles:
                bs = [1, 2, 4, 8]
                theory = [predict(profiles[tag], r, b)[0] for b in bs]
                a.plot(bs, theory, color=PURPLE, ls=":", lw=1.6, marker="x", label=f"{name} 模型")
                if short:
                    axes[1].plot(bs, [b / v for b, v in zip(bs, theory)], c=PURPLE, ls=":", marker="x")
        a.set_title(hardware(r) + "   " + desc(r))
        a.set(xticks=[1, 2, 4, 8], xlabel="B", ylabel="T(B) / T(1)", xlim=(0.8, 8.4), ylim=(0.65, 8.4))
    if short:
        axes[1].axhline(1, c=GREY, ls="--", lw=1)
        axes[1].set_title("每用户吞吐增益 · 仅算子")
        axes[1].set(xticks=[1, 2, 4, 8], xlabel="B", ylabel="B × T(1) / T(B)", xlim=(0.8, 8.4))
        axes[1].margins(y=0.35)
    else:
        for a in axes[len(panels) :]:
            a.axis("off")
    handles = {h.get_label(): h for a in axes[: len(panels)] for h in a.get_lines()}
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0.53 / fig.get_figheight()),
        ncol=len(handles),
        fontsize=9.3,
    )
    finish(
        fig,
        "03-scaling",
        "圆点 / 方点为实际观测，叉号为按 B1 专家负载等比放大的条件模型。没有实测标记的位置没有数据。",
    )


def performance(data, note):
    panels = grouped(data)
    ncols = min(3, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = panel(
        "每卡产出与请求等待",
        "横轴为单请求延迟；圆点 / 三角形为 P50，右端竖线为 P95    /    " + note,
        ncols=ncols,
        nrows=nrows,
        height=3.9 * nrows + 2.9,
        width=10 if ncols == 1 else 14,
        bottom=1.44,
    )
    for ax, (key, configs) in zip(axes, panels):
        records = []
        for name, values in configs.items():
            c, marker = style(values[0])
            ys = [v["video_s_gpu_h"] for v in values]
            ax.plot(
                [v["both_p50_s"] for v in values],
                ys,
                color=c,
                marker=marker,
                lw=1.2,
                label=name,
                linestyle="--" if values[0]["s5"] else "-",
            )
            for v, y in zip(values, ys):
                left, right = v["both_p50_s"], v["both_p95_s"]
                ax.plot([left, right], [y, y], c=c, lw=2, alpha=0.6)
                ax.plot([right], [y], c=c, marker="|", ms=11)
                ax.annotate(
                    f"B{v['b']}",
                    (left, y),
                    textcoords="offset points",
                    xytext=(3, 7),
                    fontsize=9,
                    color=c,
                )
                records.append((left, y))
        best = -1
        for x, y in sorted(records, key=lambda t: (t[0], -t[1])):
            if y > best:
                ax.scatter(x, y, s=144, edgecolors=NAVY, facecolors="none", linewidth=0.85)
                best = y
        ax.set_title(f"{hardware(values[0])}   {desc(values[0])}")
        ax.set(xlabel="请求延迟 / s", ylabel="video-s / GPU-h")
        ax.margins(x=0.13, y=0.22)
    for ax in axes[len(panels) :]:
        ax.axis("off")
    handles = {h.get_label(): h for a in axes for h in a.get_lines() if not h.get_label().startswith("_")}
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.55 / fig.get_figheight()),
    )
    finish(
        fig,
        "04-latency",
        "深色外圈标出本面板 P50 和吞吐的非支配点。分位数用经验逆 CDF；小样本 P95 不是线上尾延迟保证。",
    )


def resources(data, note):
    panels = grouped(data)
    nrows = len(panels)
    fig, axes = panel(
        "显存边界与每秒成片能耗",
        "4 × GB200   /   单卡 NVML used 峰值与四卡功率积分    /    " + note,
        ncols=2,
        nrows=nrows,
        height=nrows * 3.15 + 2.75,
        bottom=1.33,
    )
    failures = rows(HERE / "failures.csv")
    for i, (key, configs) in enumerate(panels):
        a, b = axes[2 * i : 2 * i + 2]
        a.axhline(189471 / 1024, c=RED, ls=":", lw=1.2)
        a.text(8.3, 186, "185.03 GiB", ha="right", color=RED, fontsize=9)
        for name, values in configs.items():
            r = values[0]
            c, marker = style(r)
            for ax, k in [(a, "peak_gib"), (b, "kj_s")]:
                xs, ys = [v["b"] for v in values], [v[k] for v in values]
                ax.plot(xs, ys, lw=1.6, c=c, marker=marker, label=name, ls="--" if r["s5"] else "-")
                if nrows == 1:
                    for x, y in zip(xs, ys):
                        ax.annotate(
                            f"{y:.2f}",
                            (x, y),
                            textcoords="offset points",
                            xytext=(1, -15 if k == "peak_gib" and not r["sol"] else 9),
                            color=c,
                        )
                ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
                ax.set_xlim(0.7, 8.7)
            for fail in failures:
                if fail["group"] == r["group"] and fail["peak_gib"]:
                    a.scatter(int(fail["b"]), float(fail["peak_gib"]), marker="x", color=RED, s=70)
        a.set_ylim(94, 195)
        a.set_ylabel("Peak GiB / GPU")
        a.set_title(hardware(r) + "   " + desc(r))
        b.set_ylabel("kJ / video-s")
        b.margins(y=0.28)
        a.set_xlabel("B")
        b.set_xlabel("B")
    handles = {h.get_label(): h for a in axes for h in a.get_lines() if not h.get_label().startswith("_")}
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.50 / fig.get_figheight()),
    )
    finish(
        fig, "05-resource", "红叉仅表示实测 OOM 的采样峰值。未测更大批量时只给已测下界；能耗不含主机。"
    )


def shortlist(cost):
    selected = []
    single = {}
    for p in cost:
        if p["engine"].startswith("Track C") and p["rank"] != "one pass":
            if p["dp"] == 2:
                selected.append(p)
            elif p["shape"] == "1280×720/25" and p["sec"] == 10:
                key = p["b"] == 1
                if key not in single or p["gpu_s_min"] < single[key]["gpu_s_min"]:
                    single[key] = p
        elif (
            p["rank"] == "one pass"
            and "fa_off" in p["label"]
            and p["b"] in (1, 4)
            or p["engine"].endswith("· B200")
            and p["sec"] == 10
            and p["label"] not in ("Omni FI MXFP8", "Omni FI BF16 + Sol", "Omni FI NVFP4")
        ):
            selected.append(p)
        elif p["model"] == "MiniMax H3":
            if (p["sample"] == "P02 · A" and p["sec"] == 10) or (
                p["sample"] == "InferenceX" and "C4" in p["label"]
            ):
                selected.append(p)
        elif (
            p["engine"].startswith("Track A")
            and p["sec"] == 10
            and "D3" in p["label"]
            and "720" in p["shape"]
        ):
            selected.append(p)
    return sorted(selected + list(single.values()), key=lambda p: p["gpu_s_min"])


def serving(cost):
    data = shortlist(cost)
    fig, axes = panel(
        "按一分钟成片核算：成本、延迟与画面差异",
        "同价 $4、$6 / GPU-h    /    默认 720 档 10 s；H3 5 s 并发流为 768 档。540p 为 12.5 fps，不可等质比价。",
        ncols=3,
        width=16.5,
        height=3.5 + 0.397 * len(data),
        left=0.295,
        bottom=1.3,
    )
    a, b, c = axes
    labels = []
    for i, p in enumerate(data):
        name = p["label"].replace(" · 解码前回收", "").replace("SubBlock + Cache-DiT", "SubBlock+Cache")
        if p["engine"].startswith("Track C"):
            name = name.replace("540p10", "540p").replace("720p10", "720p").replace("720p5", "720p 5s")
            name = f"C · {name.replace('_', ' ')} · B{p['b']} DP{p['dp']}"
        elif p["engine"].startswith("Light"):
            name = "LightX2V " + name.replace(" Sage2", "")
        elif p["engine"].startswith("H3"):
            name = "H3 " + name.removeprefix("H3 ") + (" · 5s" if p["sec"] == 5 else "")
        elif p["engine"].startswith("Track A"):
            name = "A · " + name
        labels.append(f"{p['n']}×{p['engine'].split(' · ')[-1]}   {name}")
        color = (
            PURPLE if p["model"] == "MiniMax H3" else TEAL if p["engine"].startswith("Track C") else BLUE
        )
        a.barh(i, p["gpu_s_min"], height=0.58, color=color, alpha=0.93)
        a.text(p["gpu_s_min"] + 105, i, f"{p['gpu_s_min']:,.0f}", va="center", color=NAVY, fontsize=9.1)
        b.plot([p["usd4"], p["usd6"]], [i, i], lw=1.8, color=color, marker="o", ms=3.5)
        b.text(p["usd6"] + 0.46, i, f"{p['usd4']:.2f} / {p['usd6']:.2f}", va="center", fontsize=8.7)
        c.scatter(p["latency_s"], i, color=color, s=24)
        if p["p95"] is not None:
            c.plot([p["p50"], p["p95"]], [i, i], color=color, marker="|")
        lp = "—" if p["lpips"] is None else f"{p['lpips']:.3f}"
        c.text(1.0, i, lp, transform=c.get_yaxis_transform(), va="center", ha="right", fontsize=9.2)
    for ax in axes:
        ax.set_ylim(len(data) - 0.25, -0.85)
        ax.set_yticks(range(len(data)))
        ax.tick_params(labelsize=9.5)
        ax.grid(axis="y", visible=False)
        for r in range(0, len(data), 2):
            ax.axhspan(r - 0.48, r + 0.48, color="#f3f7fb", zorder=-2)
    a.set_yticklabels(labels)
    b.set_yticklabels([])
    c.set_yticklabels([])
    a.set_title("GPU-s / video-min")
    b.set_title("USD / video-min")
    c.set_title("单请求延迟  ·  s")
    c.text(1.0, 1.015, "LPIPS", transform=c.transAxes, ha="right", weight="bold")
    a.set_xlim(0, max(p["gpu_s_min"] for p in data) * 1.26)
    b.set_xlim(0, max(p["usd6"] for p in data) * 1.55)
    c.set_xlim(0, max(max(p["latency_s"], p["p95"] or 0) for p in data) * 1.30)
    fig.legend(
        handles=[
            Patch(color=x, label=k)
            for x, k in ((TEAL, "本次 MAGI-2"), (BLUE, "历史 MAGI-2"), (PURPLE, "MiniMax H3"))
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.52 / fig.get_figheight()),
        ncol=3,
    )
    finish(
        fig,
        "06-cost",
        "延迟点是单次值或均值；多请求横线为 P50–P95。LPIPS 只与各自参考同组比较，— 表示无配对。不同规格、设备和并发不能解释为合批收益。",
    )


def main():
    OUT.mkdir(exist_ok=True)
    paired = load(HERE / "scaling.json")
    profiles = load(HERE / "roofline.json")["cases"]
    data = paired or load(HERE / "initial.json")
    note = "同形状第 2 轮，延迟汇总两轮" if paired else "预热后单轮；尚无同形状热复测"
    operators(data, note)
    distribution(profiles)
    ratios(data, profiles, note)
    performance(data, note)
    resources(data, note)
    serving(load(HERE / "cost.json"))


if __name__ == "__main__":
    main()
