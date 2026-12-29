"""Paired clock results. Plot returned events, not predicted playback latency."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

folder = Path(__file__).parent / "results" / "realtime"
font = Path("/System/Library/Fonts/STHeiti Light.ttc")
mpl.rcParams["font.family"] = (
    font_manager.FontProperties(fname=str(font)).get_name() if font.exists() else "Noto Sans CJK SC"
)
navy, muted, green, orange, blue = "#0C2B40", "#465D70", "#007C70", "#C25119", "#41669F"


def plot_preview(directory):
    """Plot the measured return lag for each full update in the long streams."""
    with (directory / "continuous-updates.csv").open() as f:
        events = [r for r in csv.DictReader(f) if not int(r["partial_chunk"])]
    with (directory / "continuous.csv").open() as f:
        runs = list(csv.DictReader(f))
    labels = {"fleurs": "普通话 A", "fleurs2": "普通话 B", "lecture": "连续课程"}
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.6), sharex=True, sharey=True, dpi=160)
    fig.subplots_adjust(left=0.067, right=0.965, top=0.797, bottom=0.123, hspace=0.43)
    fig.text(0.038, 0.922, "M4 单路回放，每 200 毫秒更新一次预览", fontsize=19, color=navy)
    fig.text(
        0.04,
        0.872,
        "Qwen3-ASR 0.6B    /    MLX INT8    /    1000 毫秒确认"
        "    /    24 秒上下文    /    固定 8 秒重叠",
        color=muted,
        fontsize=10.7,
    )
    upper = max(260, max(float(r["lag_max_ms"]) for r in runs) * 1.06)
    for ax, run in zip(axes, runs, strict=True):
        steps = [r for r in events if r["source"] == run["source"]]
        t = np.array([float(r["end_ms"]) / 1000 for r in steps])
        y = np.array([float(r["lag_ms"]) for r in steps])
        replay = [int(r["replayed"]) > 0 for r in steps]
        for x in t[replay]:
            ax.axvline(x, color="#CBD9E4", lw=0.85, zorder=0)
        ax.axhline(200, ls="--", color=blue, lw=1.1)
        late = y > 200
        ax.scatter(t[~late], y[~late], s=6, color=green, lw=0, alpha=0.7)
        ax.scatter(t[late], y[late], s=10, color=orange, lw=0)
        ax.set_title(labels[run["source"]], loc="left", color=navy, fontsize=11.5)
        ax.set_title(
            f"RTF {float(run['rtf']):.3f}     P95 {float(run['lag_p95_ms']):.0f} ms"
            f"     超时 {run['late']} / {run['updates']}",
            loc="right",
            fontsize=10,
            color=muted,
        )
        ax.set_xlim(0, 181)
        ax.set_ylim(0, upper)
        ax.set_xticks(np.arange(0, 181, 15))
        ax.set_ylabel("毫秒", color=muted, fontsize=9, rotation=0, labelpad=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=muted, labelsize=9, pad=5)
        ax.grid(axis="y", color="#E6EDF1", lw=0.75)
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.038,
        "横轴为音频时间（秒）。纵轴从音频块应到齐时刻算到返回，含排队。"
        "橙点超过 200 毫秒，灰色竖线为换窗后的首轮。",
        color=muted,
        fontsize=10,
    )
    fig.savefig(directory / "continuous.png", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-tag", help="Plot long streams from score_preview.py")
    args = parser.parse_args()
    if args.preview_tag:
        plot_preview(folder / args.preview_tag)
        return
    base = folder / "fixed"
    clips = json.loads((base / "clips.json").read_text())
    with (base / "lecture-updates.csv").open() as f:
        steps = [r for r in csv.DictReader(f) if int(r["chunk"]) == 200]
    t = np.array([float(r["end_ms"]) / 1000 for r in steps])
    lag = np.array([float(r["lag_ms"]) for r in steps])
    switch = np.array([int(r["replayed"]) > 0 for r in steps])
    fig, (ax, line) = plt.subplots(1, 2, figsize=(13.4, 5.45), dpi=155)
    fig.subplots_adjust(left=0.072, right=0.964, bottom=0.225, top=0.68, wspace=0.22)
    fig.text(0.031, 0.91, "M4 单路实时回放，首字出现与正式确认的时间差", color=navy, fontsize=19)
    fig.text(
        0.033,
        0.835,
        "Qwen3-ASR 0.6B    /    MLX INT8    /    24 秒上下文"
        "    /    8 秒重叠    /    保留 4 个可回退 token",
        color=muted,
        fontsize=10.8,
    )
    for a in (ax, line):
        a.grid(axis="y", color="#DFE7EC", lw=0.8)
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.tick_params(length=0, labelcolor=muted, labelsize=9, pad=6)
    ax.set_title(
        "开口至首字的中位延迟（毫秒）  ·  16 段普通话",
        loc="left",
        fontsize=11.5,
        pad=26,
        color=navy,
    )
    line.set_title(
        "200 ms 刷新时的返回延迟（毫秒）  ·  连续讲解",
        loc="left",
        fontsize=11.5,
        pad=26,
        color=navy,
    )
    x = np.arange(len(clips))
    for j, (field, label, color) in enumerate(
        [
            ("first_display", "首次显示", green),
            ("first_settled", "不再变化", blue),
            ("first_confirmed", "正式确认", orange),
        ]
    ):
        heights = [s[field + "_ms_p50"] for s in clips]
        bars = ax.bar(x + (j - 1) * 0.245, heights, 0.215, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9, color=color)
    ax.set_xticks(x, [f"{r['chunk']} ms" for r in clips])
    ax.set_ylim(0, 1670)
    ax.set_yticks([0, 400, 800, 1200, 1600])
    ax.set_xlabel("刷新周期", color=muted, fontsize=10, labelpad=8)
    line.scatter(t, lag, s=9, color=green, alpha=0.65, lw=0, label="逐轮耗时，含排队")
    line.scatter(t[switch], lag[switch], s=25, lw=0, color=orange, label="换窗首轮")
    line.axhline(200, ls="--", lw=1.45, color=blue, label="200 ms 周期")
    line.set_xlim(0, t[-1] + 0.7)
    line.set_xticks(np.arange(0, t[-1] + 0.1, 15))
    line.set_ylim(0, max(250, lag.max() * 1.12))
    line.set_xlabel("已输入音频（秒）", color=muted, fontsize=10, labelpad=8)
    for a in [ax, line]:
        a.legend(
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.005),
            frameon=False,
            ncol=3,
            labelcolor=muted,
            fontsize=9.3,
            handlelength=1.5,
            columnspacing=1.6,
            borderaxespad=0,
        )
    fig.text(
        0.033,
        0.054,
        "左图以离线检测的人声起点为基准。右图从收齐音频块到识别返回计时，虚线以上的更新超过一个刷新周期。",
        fontsize=9,
        color=muted,
    )
    fig.savefig(folder / "timing.png", facecolor="white")


if __name__ == "__main__":
    main()
