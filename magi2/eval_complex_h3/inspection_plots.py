"""Plots for the frozen keyframe assessment and independent post-hoc checks."""

import numpy as np

from data import ROOT, load


def inspections(data, sheet, finish, colors):
    ratings = data["analysis"]["ratings"]
    totals = ratings["totals"]["5"]
    profiles = data["analysis"]["summary"]["panels"]["5"]["profiles"]
    fig = sheet(
        "5 秒短片：总分、分项与 GPU 成本",
        "左：MAGI-2 相对 H3，12 个场景各算一票。右：四个画面维度总分与同批请求每视频分钟成本的均值。",
        8.4,
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.166, right=0.955, bottom=0.185, top=0.773, wspace=0.29)
    labels, rows = [], []
    for pair, name in [("bf16", "BF16"), ("fast", "加速")]:
        stats = totals[pair]
        rows.extend([stats["overall"], *stats["axes"]])
        labels.extend([name + " · " + axis for axis in ["总分", *ratings["axes"]]])
    y = np.arange(len(rows)) + np.repeat([0, 0.44], 5)
    x = np.zeros(len(rows))
    for letter, name, color in [
        ("W", "胜", colors["M"]),
        ("T", "平", "#dae3eb"),
        ("L", "负", colors["H4"]),
    ]:
        vals = np.array([r[letter] for r in rows])
        left.barh(y, vals, left=x, height=0.74, color=color, label=name)
        for ypos, xpos, count in zip(y, x, vals):
            if count:
                left.text(
                    xpos + count / 2,
                    ypos,
                    str(count),
                    va="center",
                    ha="center",
                    color="#203548" if letter == "T" else "white",
                )
        x += vals
    left.set_yticks(y, labels)
    left.set_xlim(0, 12)
    left.set_xticks([])
    left.spines["bottom"].set_visible(False)
    left.invert_yaxis()
    left.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    left.tick_params(pad=10)

    names = {"M": "MAGI-2 BF16", "MD3": "Mixed D3 S5", "MW": "W4A4 S5", "H4": "H3 BF16", "HS": "H3 加速"}
    right.set_title("左上：更便宜，抽检分更高", loc="left", pad=16)
    right.set_xlabel("平均成本 · USD / 视频分钟", labelpad=9)
    right.set_ylabel("画面总分 / 20", labelpad=9)
    right.set_axisbelow(True)
    right.grid(color="#e1e8ee")
    for g, label in names.items():
        point = profiles[g]
        cost, score = point["mean_cost"], point["mean_visual_total"]
        right.scatter(cost, score, s=112, c=colors[g], marker="o" if g in ("M", "H4") else "s", zorder=3)
        right.annotate(
            f"{label}\n${cost:.2f} / {score:.2f}",
            (cost, score),
            xytext=(10, {"H4": 23, "HS": -23}.get(g, 0)),
            textcoords="offset points",
            va="center",
            fontsize=10.5,
            arrowprops={"arrowstyle": "-", "color": colors[g], "shrinkB": 7} if g in ("H4", "HS") else None,
        )
    right.set_xlim(0, max(p["mean_cost"] for p in profiles.values()) * 1.45)
    right.margins(y=0.18)
    finish(
        fig,
        "inspection",
        "固定 seed 42。重排遮标关键帧，单一 AI 评审，非多人双盲。总差至少 2 分记胜负，分项直接比较，音频另列。\n按 5 USD/GPU·h 折算。右图只展示这 12 条短片，不是对总体画质或生产单价的估计。",
    )


def timing(data, sheet, finish, colors):
    fig = sheet(
        "推拉变焦是否锁住人物？中文抢答是否按时？",
        "左：P03 额头至下巴的像素距离，除以首 0.6 秒中位数。右：P10 · 10 秒，各条横带为未经补边的语音活动区间。",
        7.9,
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.077, right=0.965, top=0.755, bottom=0.21, wspace=0.35)
    marks = load(ROOT / "landmarks.json")["results"]
    speech = data["analysis"]["speech"]["results"]
    names = {"M": "MAGI-2 BF16", "MD3": "Mixed D3 S5", "MW": "W4A4 S5", "H4": "H3 BF16", "HS": "H3 加速"}
    left.axhline(1, ls="--", lw=1.3, color="#64798d")
    for i, (g, label) in enumerate(names.items()):
        rec = marks[f"{g}_P03_5s_720"]
        trace = np.array(rec["trace"], dtype=float)
        stats = rec["summary"]
        left.plot(
            trace[:, 0],
            trace[:, 1] / stats["start_px"],
            c=colors[g],
            lw=2,
            label=f"{label}   {stats['end_over_start']:.2f}×",
        )
        times = speech[f"{g}_P10_10s_720"]["activity_s"]
        right.broken_barh([(s, e - s) for s, e in times], (i - 0.22, 0.44), facecolors=colors[g])
    for i, label in enumerate(["女 · 杯", "男 · 鼓", "女 · 指", "男 · 鼓", "关门"]):
        right.axvspan(i * 2, (i + 1) * 2, color="#edf2f6" if not i % 2 else "white", zorder=-2)
        right.text(i * 2 + 1, -0.58, label, ha="center", va="center", fontsize=10.5)
    for ax, t, title in [
        (left, 5, "脸高比 · 1× 为锁定，图例是末段 / 开头"),
        (right, 10, "目标轮次与检测到的语音"),
    ]:
        ax.set_title(title, loc="left", fontsize=13.4, pad=14)
        ax.set_xlim(0, t)
        ax.set_xticks(np.linspace(0, t, 6))
        ax.set_xlabel("时间 · 秒", labelpad=8)
        ax.grid(axis="x", color="#dce5ec", lw=0.75)
        ax.tick_params(pad=9)
    left.legend(loc="upper left", fontsize=10)
    right.set_yticks(range(5), list(names.values()))
    right.set_ylim(4.65, -0.95)
    finish(
        fig,
        "timing",
        "补充诊断，不改评分。P03 用固定中央裁框检测，缺帧留空；姿态和遮挡也会改变投影脸高。\nP10 用 Silero VAD 检测语音活动，不区分说话人；活动延后不等于声音相对嘴部延后。",
    )
