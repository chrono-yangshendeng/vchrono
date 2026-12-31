"""Render the public request and quality appendices without filling missing cells."""

from statistics import median

from experiment import HERE, LABELS, PANEL
from records import REF, load, read, table


def md(headers, rows):
    def line(parts):
        return "| " + " | ".join(str(p).replace("|", "\\|") for p in parts) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def fmt(value, places=2):
    return f"{value:.{places}f}" if value is not None else "—"


def summarize(points):
    fields = [
        "psnr_db",
        "ssim",
        "lpips",
        "pcm_cos",
        "stft_cos",
        "mean_flow_px_s",
        "flicker_pct",
        "lap_var",
    ]
    return [
        fmt(median(a), 3 if 0 < j < 5 else 2)
        if (a := [r[k] for r in points if r[k] is not None])
        else "—"
        for j, k in enumerate(fields)
    ]


def main():
    data = load(HERE / "data.json")
    hot = [p for p in data["comparisons"] if p["source"] == "B2"]
    by_point = {(p["n"], p["group"], p["sec"], p["target"]): p for p in hot}
    out = [
        "# 测量附表",
        "下文只列完整请求。时延取同一进程相同形状的第二条；首次、额外形状启动和两步预热见 [CSV](measurements.csv)。计时到本机 MP4 写完。",
        "## 端到端秒数",
    ]
    curves = []
    for n in (8, 4):
        for g, label in LABELS.items():
            sub = [p for p in hot if p["group"] == g and p["n"] == n]
            if not sub:
                continue
            points = [(5, 720), (10, 720), (15, 720), (10, 540), (20, 720), (30, 720)]
            curves.append(
                [
                    n,
                    label,
                    *[
                        fmt(by_point.get((n, g, sec, target), {}).get("time_s"))
                        for sec, target in points
                    ],
                ]
            )
    out.append(
        md(["卡数", "配置", "5s", "10s", "15s", "540p 10s", "20s", "30s"], curves)
    )
    out.append("## 10 秒 720p 逐阶段")
    rows = [
        [
            p["n"],
            p["label"],
            *[
                fmt(p[k], 3)
                for k in (
                    "encode_s",
                    "denoise_s",
                    "step_s",
                    "bridge_s",
                    "decode_s",
                    "mux_s",
                    "time_s",
                    "per_gpu",
                    "peak_gib",
                    "mean_w",
                    "rss_gib",
                    "cost",
                )
            ],
        ]
        for p in hot
        if p["sec"] == 10 and p["target"] == 720
    ]
    out.append(
        md(
            [
                "卡",
                "档位",
                "编码",
                "去噪",
                "均步",
                "过渡",
                "解码",
                "封装等",
                "E2E",
                "帧/s/卡",
                "峰值 GiB",
                "W/卡",
                "RSS GiB",
                "$/视频分钟",
            ],
            rows,
        )
    )
    out.append("## 4 → 8 卡扩展")
    rows = [
        [
            LABELS[x["group"]],
            x["target"],
            x["sec"],
            fmt(x["t4"]),
            fmt(x["t8"]),
            fmt(x["per_gpu4"], 4),
            fmt(x["per_gpu8"], 4),
            fmt(x["speedup"], 3),
            fmt(x["efficiency"] * 100, 1),
        ]
        for x in data["expansion"]
    ]
    if rows:
        out.append(
            md(
                [
                    "档位",
                    "规格",
                    "秒",
                    "4 卡 s",
                    "8 卡 s",
                    "4 卡 帧/s/卡",
                    "8 卡 帧/s/卡",
                    "倍数",
                    "效率 %",
                ],
                rows,
            )
        )
    else:
        out.append(
            "指定实例结束，未取得 LightX2V 4 卡点。不能用 B1 的四卡配置或历史 GB200 代替，故无扩展效率。"
        )
    out.append("## 配对消融")
    out.append(
        "倍数为对照耗时 / 实验耗时。T8 是 FP8 Dense Sage2（不选块），B8 是 BF16 FA4。15 秒没有 T8，只计算相对 B8 的整栈比。"
    )
    out.append(
        md(
            ["实验", "对照", "平均单步 ×", "去噪 ×", "端到端 ×"],
            [
                [
                    x["test"].removesuffix("_repeat"),
                    x["control"].split("_")[0],
                    fmt(x["step_x"], 3),
                    fmt(x["denoise_x"], 3),
                    fmt(x["e2e_x"], 3),
                ]
                for x in data["effects"]
            ],
        )
    )
    out.append("## 质量 · 主面板和深测")
    fields = ["PSNR dB", "SSIM", "LPIPS", "PCM", "STFT", "流 px/s", "闪烁 %", "锐度"]
    q = data["quality"]
    for sec in (5, 10):
        rows = []
        for g in PANEL:
            sub = [
                x for x in q if x["main"] and x["group"] == g and x["seconds"] == sec
            ]
            if sub:
                rows.append([LABELS[g], len(sub), *summarize(sub)])
        out += [f"### {sec} 秒 · 逐片中位数", md(["档位", "n", *fields], rows)]
    out.append("## 对照参考切换")
    out.append(
        "同一个 B1 文件，左侧以原报告 RBA Dense 为参照，右侧以本次 LightX2V BF16 为参照。两组数字的差异来自参考变更，不能计作引擎退化。"
    )
    bridge = []
    ours = {r["id"]: r for r in q}
    for old in read(REF / "quality.csv"):
        if (
            old["group"] not in ("P", "SF")
            or old["ref_group"] != "D"
            or old["id"] not in ours
        ):
            continue
        r = ours[old["id"]]
        bridge.append(
            {
                "id": old["id"],
                "B1_reference": old["reference"],
                "B2_reference": r["reference"],
                **{
                    f"B1_{k}": float(old[k])
                    for k in ("ssim", "lpips", "pcm_cos", "stft_cos")
                },
                **{f"B2_{k}": r[k] for k in ("ssim", "lpips", "pcm_cos", "stft_cos")},
            }
        )
    table("bridge.csv", bridge)
    out.append(
        md(
            ["原片", "B1 SSIM", "B1 LPIPS", "B2 SSIM", "B2 LPIPS"],
            [
                [
                    x["id"],
                    *[
                        fmt(x[k], 4)
                        for k in ("B1_ssim", "B1_lpips", "B2_ssim", "B2_lpips")
                    ],
                ]
                for x in bridge
            ],
        )
    )
    out.append("## 同帧审片索引")
    for key, item in load(HERE / "media.json").items():
        if "sheet" not in item:
            continue
        out.append(f"### {key}")
        links = [f"[高清 PNG]({item['sheet']})"] + [
            f"[{name} MP4]({g['path']})" for name, g in item["grids"].items()
        ]
        out.append(" · ".join(links))
        out.append(load(HERE / "observations.json")[key])
        rows = [
            [r["id"], *summarize([r])]
            for r in q
            if f"{r['scene']}_{r['seconds']}s" == key
        ]
        out.append(md(["样本", *fields], rows))
    (HERE / "appendix.md").write_text("\n\n".join(out) + "\n")


if __name__ == "__main__":
    main()
