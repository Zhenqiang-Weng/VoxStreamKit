"""Plot measured M4 strategy costs and paired correct-initial latency."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent / "results" / "realtime" / "strategy"
NAVY, GRAY, GRID = "#142E42", "#465F72", "#DDE7EC"
SERIES = {
    "official2000": ("官方策略复现    2 秒更新", "#C1501B"),
    "stream200": ("VoxStreamKit    200 ms 预览 / 1 秒确认", "#007E71"),
}


def read_csv(name):
    with (ROOT / name).open() as file:
        return list(csv.DictReader(file))


def plot_verification(steps):
    """Same packets, same preview clock. Keep every late update visible."""
    modes = {"stream200": ("逐个解码", "#8A7280"), "draft200": ("批量验证", "#007E71")}
    names = {"fleurs": "FLEURS  A", "fleurs2": "FLEURS  B", "lecture": "连续课程"}
    fig, axes = plt.subplots(3, 1, figsize=(12.6, 8), dpi=160, sharex=True)
    fig.subplots_adjust(left=0.075, right=0.957, top=0.822, bottom=0.135, hspace=0.47)
    fig.text(0.035, 0.927, "200 ms 预览能否按时返回？", fontsize=20, color=NAVY)
    fig.text(
        0.035,
        0.878,
        "Apple M4    /    Qwen3-ASR-0.6B-hf    /    MLX INT8    /    1 秒确认",
        fontsize=10,
        color=GRAY,
    )
    labels = [Line2D([], [], color=c, lw=2.2, label=n) for n, c in modes.values()]
    labels.append(Line2D([], [], color="#CA480A", ls="--", lw=1.3, label="200 ms 期限"))
    fig.legend(
        handles=labels,
        loc="upper right",
        bbox_to_anchor=(0.969, 0.978),
        ncol=3,
        frameon=False,
        labelcolor=NAVY,
        fontsize=10,
    )
    for (source, name), ax in zip(names.items(), axes, strict=True):
        ax.set_title(name, loc="left", fontsize=11, color=NAVY, pad=6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=GRAY, length=0, pad=6, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.65)
        ax.set_xlim(0, 180)
        ax.set_xticks(np.arange(0, 181, 15))
        ax.axhline(200, color="#CA480A", ls="--", lw=1.1)
        peak = 0
        for idx, (policy, (label, color)) in enumerate(modes.items()):
            sel = [
                u
                for u in steps
                if u["policy"] == policy and u["source"] == source and u["partial"] == "0"
            ]
            x = np.array([float(u["end_ms"]) / 1000 for u in sel])
            y = np.array([float(u["lag_ms"]) for u in sel])
            peak = max(peak, max(y))
            late = y > 200
            ax.plot(x, y, color=color, lw=0.8, alpha=0.73 if idx == 0 else 0.93)
            ax.scatter(x[late], y[late], s=11, color=color, zorder=4)
            ax.text(
                0.61 + 0.21 * idx,
                1.06,
                f"{label}    超时 {late.sum()} / {len(y)}",
                transform=ax.transAxes,
                fontsize=9.5,
                color=color,
            )
        # The second recording can build a queue. Change only the vertical range.
        interval = 100 if peak < 450 else 200
        ceiling = max(300, int(np.ceil(peak / interval)) * interval)
        ax.set_yticks(np.arange(0, ceiling + 1, interval))
        ax.set_ylim(0, ceiling + 8)
        ax.set_ylabel("毫秒", color=GRAY, fontsize=9)
    axes[-1].set_xlabel("已输入音频  /  秒", color=GRAY, fontsize=9, labelpad=6)
    fig.text(
        0.04,
        0.036,
        "从音频块应当到齐算到转写返回，包含排队。每个圆点代表一次超时，"
        "保留各条录音的所有完整更新。纵轴按各录音峰值调整。",
        color=GRAY,
        fontsize=9.3,
    )
    fig.savefig(ROOT / "verification.png")
    plt.close(fig)


def main():
    font = Path("/System/Library/Fonts/STHeiti Light.ttc")
    mpl.rcParams["font.family"] = (
        font_manager.FontProperties(fname=str(font)).get_name()
        if font.exists()
        else "Noto Sans CJK SC"
    )
    fig = plt.figure(figsize=(13, 8), dpi=160, facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        left=0.074,
        right=0.965,
        top=0.796,
        bottom=0.145,
        wspace=0.245,
        hspace=0.61,
        height_ratios=[1.06, 1],
    )
    perf, memory, delays = (
        fig.add_subplot(grid[index]) for index in [(0, 0), (0, 1), (1, slice(None))]
    )
    fig.text(0.035, 0.931, "M4 长语音实测", fontsize=21, weight="bold", color=NAVY)
    fig.text(
        0.035,
        0.883,
        "Qwen3-ASR-0.6B-hf     /     MLX    FP16 音频编码器 + INT8 文本解码器     /     16 GB",
        fontsize=10,
        color=GRAY,
    )
    legend = [Line2D([], [], color=c, marker="o", lw=2, ms=5, label=n) for n, c in SERIES.values()]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.983),
        frameon=False,
        fontsize=10.5,
        labelcolor=NAVY,
        labelspacing=0.8,
    )
    steps = read_csv("updates.csv")
    for policy, (_, color) in SERIES.items():
        data = [r for r in steps if r["policy"] == policy and r["partial"] == "0"]
        time = np.array([float(r["end_ms"]) / 1000 for r in data])
        group = np.ceil(time / 2).astype(int)
        buckets = np.unique(group)
        for axis, key, scale, reduce in [
            (perf, "wall_ms", 1, np.median),
            (memory, "mlx_peak_mib", 1024, np.max),
        ]:
            y = np.array([float(r[key]) for r in data]) / scale
            axis.plot(buckets * 2, [reduce(y[group == b]) for b in buckets], lw=1.9, color=color)
    for ax, title in [(perf, "单轮计算耗时  /  ms"), (memory, "MLX 活跃内存峰值  /  GiB")]:
        ax.set_title(title, loc="left", color=NAVY, pad=11, fontsize=12, weight="bold")
        ax.set_xticks(np.arange(0, 181, 30))
        ax.set_xlim(0, 180)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("已输入音频  /  秒", labelpad=7, color=GRAY, fontsize=9)
    points = read_csv("onsets.csv")
    values = {
        p: {
            r["clip"]: float(r["first_settled_ms"])
            for r in points
            if r["policy"] == p and r["status"] == "matched"
        }
        for p in SERIES
    }
    keys = [k for k in values["official2000"] if k in values["stream200"]]
    x = np.arange(len(keys))
    a, b = [np.array([v[k] for k in keys]) for v in values.values()]
    delays.vlines(x, a, b, lw=1.6, color="#B6C7CD")
    for y, (_, c) in zip([a, b], SERIES.values(), strict=True):
        delays.scatter(x, y, color=c, s=28, zorder=3)
    delays.set_xlim(-0.7, len(x) - 0.3)
    delays.set_ylim(bottom=0)
    delays.set_xticks(
        x,
        [
            ("B" if name.startswith("fleurs2") else "A") + f"{int(name[-2:]) + 1:02d}"
            for name in keys
        ],
    )
    delays.set_title(
        f"开口到正确首字稳定  /  ms      两组均匹配的 {len(keys)} 个句首",
        loc="left",
        color=NAVY,
        pad=11,
        fontsize=12,
        weight="bold",
    )
    for ax in [perf, memory, delays]:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(axis="both", colors=GRAY, length=0, pad=6, labelsize=8.5)
    total = json.loads((ROOT / "summary.json").read_text())["runs"]["stream200"]["cost"][
        "duration_s"
    ]
    fig.text(
        0.035,
        0.062,
        f"上图合并三条长录音（{total:.2f} 秒），每 2 秒取完整更新的耗时中位数和内存最大值。"
        "下图按 FLEURS A、B 原句序配对，含分块等待和排队。",
        color=GRAY,
        fontsize=9.2,
    )
    fig.text(
        0.035,
        0.025,
        "两组均在本机原速回放。官方策略使用同一套 MLX 权重重现，不能代表 vLLM 的运行速度。",
        color=GRAY,
        fontsize=9.2,
    )
    fig.savefig(ROOT / "comparison.png")
    plt.close(fig)
    if any(step["policy"] == "draft200" for step in steps):
        plot_verification(steps)


if __name__ == "__main__":
    main()
