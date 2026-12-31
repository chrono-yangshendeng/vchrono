"""Show where acoustic activity and *observed* lip openings occur, not a sync score."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from charts import GRID, INK, SUB, chart, finish
from corpus import HERE, LABEL, key, load

LEFT, RIGHT, VOICE = "#087b73", "#b24d2d", "#d6e7f6"


def main():
    speech = load(HERE / "speech.json")["results"]
    faces = load(HERE / "faces.json")["results"]
    keys = ["D", "H", "P", "S4B", "O", "ON", "S", "SF", "SU"]
    f = chart(
        "对白复核  /  语音活动与口形开合",
        "蓝底为语音，竖线为目标轮次。曲线是唇内距 / 嘴宽（0–1）；比值超过 1 用三角标出，原值保留。只画双脸可见帧，空白不代表闭嘴。",
        15,
    )
    for j, (scene, sec, title, limits) in enumerate(
        [
            ("P09", 5, "英语抢答 · 5 s", [1, 2, 3, 3.8]),
            ("P10", 5, "普通话 · 5 s", [1, 2, 3, 4]),
            ("P10", 10, "普通话 · 10 s", [2, 4, 6, 8]),
        ]
    ):
        x = 0.147 + j * 0.285
        f.text(x, 0.85, title, fontsize=14, weight=620)
        for i, g in enumerate(keys):
            k = key(g, scene, sec)
            row = speech.get(k)
            y = 0.758 - i * 0.078
            ax = f.add_axes([x, y, 0.251, 0.065])
            ax.set_xlim(0, sec)
            ax.set_ylim(-0.02, 1.15)
            ax.set_xticks(range(0, sec + 1, sec // 5))
            ax.set_yticks([])
            ax.tick_params(length=0, labelbottom=i == len(keys) - 1, labelsize=10)
            ax.spines["left"].set_visible(False)
            for t in limits:
                ax.axvline(t, color=GRID, ls=":", lw=1.5)
            if j == 0:
                f.text(0.04, y + 0.03, LABEL[g], color=INK, fontsize=11.2)
            if row is None:
                ax.text(0.05, 0.45, "无配对样本", transform=ax.transAxes, color=SUB)
                continue
            for a, b in row["activity_s"]:
                ax.axvspan(a, b, color=VOICE, linewidth=0)
            face = faces.get(k)
            if face:
                trace = np.asarray(face["trace"], dtype=float)
                for idx, c in [(1, LEFT), (2, RIGHT)]:
                    gap = trace[:, idx]
                    ax.plot(
                        trace[:, 0],
                        np.minimum(gap, 1),
                        lw=1.5,
                        color=c,
                        marker=".",
                        ms=2,
                    )
                    clipped = gap > 1
                    ax.scatter(
                        trace[clipped, 0],
                        np.ones(clipped.sum()),
                        color=c,
                        s=15,
                        marker="^",
                    )
            n = face["summary"]["usable"] if face else 0
            ax.text(
                0.99,
                0.985,
                f"ASR CER {row['cer'] * 100:.0f}%   ·   可见 {n} 帧",
                transform=ax.transAxes,
                ha="right",
                va="top",
                color=SUB,
                fontsize=9,
            )
    f.legend(
        handles=[
            Patch(color=VOICE, label="Silero VAD"),
            Line2D([0], [0], color=LEFT, label="画面左侧"),
            Line2D([0], [0], color=RIGHT, label="画面右侧"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.057),
        ncol=3,
    )
    finish(
        f,
        "speech",
        "横轴为原生视频秒数。Whisper small 只给语言，主 CER 不做 VAD 裁切；字幕不等于人工听辨。侧别是画面位置，转头与遮挡会影响观测。",
    )


if __name__ == "__main__":
    main()
