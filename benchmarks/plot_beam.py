"""Plot shared-onset and per-round results from --reviews or --fusions."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

ROOT = Path(__file__).parent / "results" / "realtime" / "beam"
NAVY, GRAY, GRID = "#132F43", "#526A7A", "#DFE8EC"
TEAL, BLUE, ORANGE = "#007969", "#225E94", "#BF460E"
LABELS = {
    "draft200": "固定回退",
    "adaptive": "仅动态回退",
    "beam2": "Beam 2",
    "beam3": "Beam 3",
    "beam4": "Beam 4",
    "fusion3": "融合 3 轮",
    "fusion4": "融合 4 轮",
    "fusion5": "融合 5 轮",
}


def plot(directory):
    data = json.loads((directory / "summary.json").read_text())
    runs, onsets = data["runs"], data["paired"]
    baseline = runs["draft200"]
    fusion = "fusion" in baseline
    labels = dict(LABELS, draft200="不融合") if fusion else LABELS
    font = Path("/System/Library/Fonts/STHeiti Light.ttc")
    mpl.rcParams["font.family"] = (
        font_manager.FontProperties(fname=str(font)).get_name()
        if font.exists()
        else "Noto Sans CJK SC"
    )
    fig = plt.figure(figsize=(13, 7.3), dpi=160, facecolor="white")

    def label(x, y, value, size=11, color=NAVY, ha="left"):
        fig.text(x, y, value, fontsize=size, color=color, ha=ha, va="center")

    label(0.044, 0.934, "固定回退下的跨轮候选融合" if fusion else "动态回退与局部二次解码", 20)
    label(
        0.955, 0.936, "Apple M4     /     Qwen3-ASR-0.6B-hf     /     MLX INT8", 11, GRAY, "right"
    )
    label(
        0.045,
        0.874,
        f"200 ms 预览，1000 ms 确认      ·      每组 {baseline['cost']['duration_s']:.1f} 秒"
        f"      ·      {baseline['reference']} 个计分字符"
        f"      ·      各组共同识对 {onsets['draft200']['n']} / {baseline['onsets']} 个句首",
        11,
        GRAY,
    )
    left = 0.045
    columns = [0.22, 0.35, 0.485, 0.665, 0.85]
    label(left, 0.793, "策略", 10, GRAY)
    for x, name in zip(
        columns,
        ("旧录音 CER", "新录音 CER", "合计 CER", "首字 P50 / P95  (ms)", "每轮 P50 / P95  (ms)"),
        strict=True,
    ):
        label(x, 0.793, name, 10, GRAY, "center")
    policies = list(runs)
    for i, p in enumerate(policies):
        y = 0.743 - i * 0.204 / (len(policies) - 1)
        if i % 2 == 0:
            fig.add_artist(
                plt.Rectangle(
                    (0.035, y - 0.026),
                    0.93,
                    0.051,
                    transform=fig.transFigure,
                    color="#F2F7F8",
                    zorder=-1,
                )
            )
        label(left, y, labels[p])
        r, t, c = runs[p], onsets[p], runs[p]["cost"]
        values = [
            f"{r['old']['cer']:.2f}%",
            f"{r['new']['cer']:.2f}%",
            f"{r['cer']:.2f}%",
            f"{t['correct_p50_ms']:.0f}  /  {t['correct_p95_ms']:.0f}",
            f"{c['p50_ms']:.0f}  /  {c['p95_ms']:.0f}",
        ]
        for j, (x, value) in enumerate(zip(columns, values, strict=True)):
            label(x, y, value, 11, TEAL if j == 2 else NAVY, "center")

    axes = [fig.add_axes((x, 0.128, 0.36, 0.286)) for x in (0.123, 0.604)]
    ys = np.arange(len(policies))
    for ax in axes:
        ax.set_yticks(ys, [labels[p] for p in policies])
        ax.set_ylim(len(ys) - 0.5, -0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=GRAY, labelsize=9.5)
    label(left, 0.463, "每轮调用 P95   (ms)", 12)
    label(0.287, 0.463, "● 预览", 10, TEAL)
    label(0.352, 0.463, "● 确认", 10, BLUE)
    label(0.414, 0.463, "200 ms", 10, ORANGE)
    a, b = axes
    preview = [runs[p]["review"]["preview"]["p95_ms"] for p in policies]
    confirm = [runs[p]["review"]["confirm"]["p95_ms"] for p in policies]
    shift = 0.115 if fusion else 0.0
    for i, (x1, x2) in enumerate(zip(preview, confirm, strict=True)):
        a.plot([x1, x2], [i - shift, i + shift], color="#B0C8D1", lw=2)
    a.axvline(200, color=ORANGE, ls="--", lw=1.2)
    for times, color, side in [(preview, TEAL, -1), (confirm, BLUE, 1)]:
        a.scatter(times, ys + side * shift, color=color, s=48, zorder=4)
        for y, value in enumerate(times):
            align = side if preview[y] <= confirm[y] else -side
            a.annotate(
                f"{value:.0f}",
                (value, y + side * shift),
                (align * 8, 0),
                textcoords="offset points",
                va="center",
                ha="right" if align < 0 else "left",
                fontsize=9,
                color=color,
            )
    a.set_xlim(0, max(250, max(preview + confirm) + 25))
    label(0.527, 0.463, f"超时次数   /   {baseline['cost']['full_steps']} 轮", 12)
    label(0.769, 0.463, "■ 确认轮" if fusion else "■ 发生在搜索轮", 10, ORANGE)
    label(0.894, 0.463, "■ 预览轮" if fusion else "■ 其他轮", 10, GRAY)
    counts = np.array([runs[p]["cost"]["late"] for p in policies])
    kind = "confirm" if fusion else "searched"
    highlighted = np.array([runs[p]["review"][kind]["late"] for p in policies])
    b.barh(ys, highlighted, height=0.5, color=ORANGE)
    b.barh(ys, counts - highlighted, left=highlighted, height=0.5, color="#7B92A1")
    b.set_xlim(0, max(10, max(counts) * 1.12))
    for y, count in enumerate(counts):
        b.annotate(
            str(count),
            (count, y),
            (6, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=NAVY,
        )
    label(
        left,
        0.041,
        "首字从语音起点计到首次正确显示。每轮调用只计处理时间，"
        "超时按音频到期至字幕返回超过 200 ms 统计，包含排队。",
        9.5,
        GRAY,
    )
    fig.savefig(directory / "comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    plot(parser.parse_args().results)
