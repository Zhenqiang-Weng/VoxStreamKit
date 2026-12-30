"""Plot the measured 10-minute run. All panels share the same wall clock."""

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

if __package__:
    from .score_soak import OUT, rows
else:
    from score_soak import OUT, rows

INK, MUTED, GRID = "#122F46", "#4E677B", "#DCE6ED"
TEAL, BLUE, AMBER, RED = "#087D74", "#285D9D", "#CE700F", "#B53126"


def plot(out):
    stats = json.loads((out / "summary.json").read_text())
    s = stats["overall"]
    updates = rows(out / "updates.csv")
    memory = rows(out / "memory.csv")
    sessions = rows(out / "sessions.csv")
    font = Path("/System/Library/Fonts/STHeiti Light.ttc")
    mpl.rcParams["font.family"] = (
        font_manager.FontProperties(fname=str(font)).get_name()
        if font.exists()
        else "Noto Sans CJK SC"
    )
    fig = plt.figure(figsize=(13, 10.2), dpi=150, facecolor="white")
    axes = fig.subplots(4, 1, gridspec_kw={"height_ratios": [0.7, 1.4, 1.1, 1.2]})
    fig.subplots_adjust(left=0.08, right=0.965, top=0.845, bottom=0.105, hspace=0.64)
    fig.text(0.04, 0.94, "M4 四路实时转写  /  10 分钟随机进出", color=INK, fontsize=22)
    fig.text(
        0.96,
        0.944,
        "Qwen3-ASR-0.6B    ·    MLX INT8    ·    16 GB",
        ha="right",
        color=MUTED,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.901,
        f"原速输入    /    200 ms 预览    /    1000 ms 确认"
        f"         {stats['sessions']} 个连接    ·    {stats['replacements']} 次补位"
        f"    ·    四路同时送音频占 {stats['four_input_pct']:.2f}%",
        fontsize=11,
        color=MUTED,
    )

    def panel(ax, title, detail):
        ax.set_xlim(0, 10)
        ax.set_xticks(range(11))
        ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=6, labelbottom=ax is axes[-1])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="both", lw=0.65, color=GRID)
        ax.axvline(5, color="#98ACBA", lw=0.9, ls="--", zorder=1)
        ax.text(0, 1.09, title, transform=ax.transAxes, color=INK, fontsize=12, va="bottom")
        ax.text(
            1,
            1.09,
            detail,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=MUTED,
            fontsize=10,
        )

    ax = axes[0]
    panel(ax, "会话与补位", "蓝绿色为正常转写，橙色为主动取消，红色为直接关闭连接")
    ax.set_ylim(3.6, -0.6)
    ax.set_yticks(range(4), labels=[f"流 {i + 1}" for i in range(4)])
    for e in sessions:
        color = {"finish": TEAL, "cancel": AMBER, "disconnect": RED}[e["mode"]]
        ax.barh(
            e["lane"],
            (e["stop_ms"] - e["start_ms"]) / 60000,
            left=e["start_ms"] / 60000,
            height=0.67,
            color=color,
            edgecolor="white",
            linewidth=1,
        )

    ax = axes[1]
    panel(
        ax,
        "返回延迟  /  ms",
        f"全程 P95 为 {s['p95_ms']:.1f} ms    ·    {s['late']} / {s['updates']} 轮超过 200 ms",
    )
    times = np.array([e["due_ms"] for e in updates]) / 60000
    delay = np.array([e["lag_ms"] for e in updates])
    grid = np.arange(120)
    peak = max(300, math.ceil(float(delay.max()) / 50) * 50)
    ax.set_ylim(0, peak)
    ax.set_yticks(np.arange(0, peak + 1, 100 if peak <= 500 else 200))
    ax.axhline(200, color=RED, lw=1, ls="--")
    for p, c in [(50, TEAL), (95, BLUE)]:
        values = [np.percentile(delay[(times * 12 >= i) & (times * 12 < i + 1)], p) for i in grid]
        ax.plot((grid + 0.5) / 12, values, color=c, lw=1.6, label=f"P{p}")
    high = delay > 200
    ax.scatter(times[high], delay[high], s=10, color=RED, lw=0, alpha=0.8, zorder=3)
    ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=9,
        ncol=2,
        labelcolor=INK,
        handlelength=1.45,
        borderaxespad=0.2,
    )

    ax = axes[2]
    panel(
        ax,
        "服务进程物理内存  /  MiB",
        f"250 ms 采样    ·    峰值 {stats['footprint_peak_mib']:.0f} MiB"
        f"    ·    清空会话 5 秒后 {stats['footprint_after_mib']:.0f} MiB",
    )
    ft = np.array([e["footprint_mib"] for e in memory])
    t = np.array([e["t_ms"] for e in memory]) / 60000
    ax.plot(t, ft, color="#A7C5DF", lw=0.65)
    ax.plot(
        (grid + 0.5) / 12,
        [np.mean(ft[(t * 12 >= i) & (t * 12 < i + 1)]) for i in grid],
        color=BLUE,
        lw=1.6,
    )
    ax.axhline(stats["footprint_before_mib"], color=MUTED, ls="--", lw=0.9)
    ax.set_ylim(
        100 * math.floor(min(ft.min(), stats["footprint_before_mib"]) / 100) - 30,
        100 * math.ceil(ft.max() / 100) + 20,
    )
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(200))

    ax = axes[3]
    h1, h2 = stats["halves"]
    panel(
        ax,
        "正常收尾会话的 CER  /  %",
        f"前 5 分钟 {h1['cer_pct']:.2f}%    ·    后 5 分钟 {h2['cer_pct']:.2f}%"
        f"    ·    各 {h2['chars']} 个参考字",
    )
    cer = [m["cer_pct"] for m in stats["minutes"]]
    ax.set_ylim(0, 5 * math.ceil((max(v for v in cer if v is not None) + 2.7) / 5))
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    for i, v in enumerate(cer):
        if v is None:
            ax.text(i + 0.5, 1, "无终稿", ha="center", fontsize=9, color=MUTED)
        else:
            ax.bar(i + 0.5, v, width=0.69, color=TEAL if i < 5 else BLUE)
            ax.text(i + 0.5, v + 0.4, f"{v:.2f}%", ha="center", color=INK, fontsize=9.5)
    ax.set_xlabel("压测时间（分钟）", fontsize=10, color=MUTED, labelpad=7)
    fig.text(
        0.04,
        0.024,
        "延迟曲线按 5 秒分组，红点为超时轮次。内存深色线为 5 秒均值，虚线为启动测试前的占用。"
        "CER 按录音结束分钟计入，前后半程使用配对会话。",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(out / "timeline.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    plot(parser.parse_args().out)
