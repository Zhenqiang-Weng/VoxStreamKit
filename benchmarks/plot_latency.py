"""Optional chart from measured CSV rows. Requires Matplotlib and a Chinese font."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).parent / "results"
font = Path("/System/Library/Fonts/STHeiti Light.ttc")
if font.exists():
    mpl.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
else:
    mpl.rcParams["font.family"] = "Noto Sans CJK SC"
mpl.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), dpi=150)
fig.subplots_adjust(left=0.072, right=0.974, bottom=0.22, top=0.69, wspace=0.155)
fig.text(0.038, 0.913, "缩短音频上下文后，长语音后段的延迟趋于平稳", fontsize=20, color="#0F2B42")
fig.text(
    0.04,
    0.837,
    "Apple M4   /   MLX INT8   /   每秒一次解码   /   4 秒音频编码窗口",
    fontsize=11,
    color="#45576C",
)
colors = ["#65778F", "#B25C22", "#007D70"]
for ax, name, title in zip(
    axes,
    ["fleurs", "narration"],
    ["FLEURS 普通话拼接录音   ·   169 秒", "连续中文合成语音   ·   142 秒"],
    strict=True,
):
    ax.set_title(title, loc="left", pad=11, fontsize=12, color="#102C42")
    for i, (folder, mode, legend) in enumerate(
        [
            ("", "exact", "全上下文，重放文本"),
            ("", "shift", "全上下文，旋转文本 KV"),
            ("windowed", "rolling24", "24 秒窗口，保留 8 秒"),
        ]
    ):
        with (ROOT / folder / (name + "-" + mode + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        seconds = np.array([float(r["end_ms"]) / 1000 for r in rows])
        ms = np.array([float(r["compute_ms"]) for r in rows])
        x, y = [], []
        for t in range(0, len(ms), 10):
            x.append(seconds[t : t + 10].mean())
            y.append(np.median(ms[t : t + 10]))
        ax.plot(x, y, marker="o", lw=2.2, ms=3.2, c=colors[i], label=legend)
    ax.set_xlim(0, seconds[-1] + 1)
    ax.set_ylim(0, 480)
    ax.set_xticks(np.arange(0, seconds[-1] + 1, 30))
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.tick_params(length=0, labelsize=10, pad=6, labelcolor="#435266")
    ax.grid(axis="y", c="#DCE3E9", lw=0.8)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("已输入音频（秒）", fontsize=10, color="#425669", labelpad=8)
axes[0].set_ylabel("每轮耗时（毫秒）", fontsize=10, color="#425669", labelpad=6)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=10.5,
    bbox_to_anchor=(0.5, 0.056),
    columnspacing=3,
)
fig.text(
    0.5,
    0.026,
    "每 10 轮取中位数，末组使用剩余轮次。耗时包含模型计算，不含加载和等待音频。",
    ha="center",
    fontsize=9,
    color="#576B80",
)
fig.savefig(ROOT / "latency.png", facecolor="white")
