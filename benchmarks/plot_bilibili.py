"""Visualize actual per-update latency and token counts for the long public speech."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

ROOT = Path(__file__).parent / "results" / "bilibili"
font = Path("/System/Library/Fonts/STHeiti Light.ttc")
mpl.rcParams["font.family"] = (
    font_manager.FontProperties(fname=str(font)).get_name() if font.exists() else "Noto Sans CJK SC"
)
with (ROOT / "speech-rolling24.csv").open() as f:
    rows = list(csv.DictReader(f))


def field(name):
    return np.array([float(r[name]) for r in rows])


t = field("end_ms") / 1000
elapsed = field("compute_ms")
active = field("cached_audio") + field("replayed_audio") + field("encoded_audio")
transition = field("evicted_audio") > 0
p95 = np.percentile(elapsed, 95)
navy, muted, green, orange = "#0F2B42", "#455F72", "#007D70", "#BC491E"
fig, (lat, ctx) = plt.subplots(2, 1, figsize=(11, 6.8), dpi=150, sharex=True)
fig.subplots_adjust(left=0.077, right=0.961, top=0.756, bottom=0.155, hspace=0.49)
fig.text(0.044, 0.92, "连续会议发言中的计算耗时和上下文长度", fontsize=21, color=navy)
fig.text(
    0.046,
    0.86,
    f"Apple M4   /   MLX INT8   /   {len(rows)} 次推理   /   {transition.sum()} 次滑窗"
    f"   /   每秒刷新   /   计算实时率 {elapsed.sum() / (1000 * t[-1]):.3f}",
    fontsize=11,
    color=muted,
)
for ax in (lat, ctx):
    ax.set_xlim(0, np.ceil(t[-1] / 10) * 10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", c="#DAE4EC", lw=0.8)
    ax.tick_params(length=0, labelsize=9.5, labelcolor=muted, pad=6)
    ax.set_axisbelow(True)

lat.set_title("单次推理（毫秒）", fontsize=12, loc="left", color=navy, pad=9)
lat.scatter(
    t[~transition], elapsed[~transition], s=10, c="#7B91A9", alpha=0.7, lw=0, label="普通更新"
)
lat.scatter(t[transition], elapsed[transition], s=18, c=orange, lw=0, label="换窗后首轮")
lat.axhline(p95, c=green, lw=1.6, ls="--", label=f"P95   {p95:.0f} ms")
lat.set_ylim(0, max(300, elapsed.max() * 1.05))
lat.set_yticks([0, 100, 200, 300])
ctx.set_title("当前窗口（token 数）", fontsize=12, loc="left", color=navy, pad=9)
ctx.plot(t, active, color=green, lw=1.35, label=f"音频，最多 {active.max():.0f}")
ctx.fill_between(t, 0, active, color=green, alpha=0.07)
prefix = field("prefix_tokens")
ctx.plot(t, prefix, color="#485F91", lw=1.25, label=f"文本前缀，最多 {prefix.max():.0f}")
ctx.set_ylim(0, 338)
ctx.set_yticks([0, 104, 208, 312])
ctx.set_xticks(np.arange(0, 481, 60))
ctx.set_xlabel("已输入音频（秒）", fontsize=10, labelpad=7, color=muted)
for ax in (lat, ctx):
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.01, 1),
        frameon=False,
        labelcolor=muted,
        fontsize=10,
        ncol=3,
    )
fig.text(
    0.045,
    0.038,
    "B 站公开讲话   ·   BV1LcA3eXE3b    |    24 秒窗口，每次丢弃 16 秒，保留 8 秒"
    "    |    耗时不含收音等待和模型加载",
    fontsize=9,
    color=muted,
)
fig.savefig(ROOT / "rolling.png", facecolor="white")
