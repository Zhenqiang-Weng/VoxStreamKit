"""Render measured ASR updates against the input audio on the same clock."""

import argparse
import json
import math
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1600, 900, 50
MINT, SKY, ORANGE = "#5FF0C0", "#90AEFF", "#FFAC70"
WHITE, MUTED, FAINT = "#F1F5FD", "#AFBCD2", "#8393AB"
PANEL, BORDER = "#111F32", "#2C4056"
FONTS = Path("/System/Library/Fonts")


@dataclass(frozen=True)
class Display:
    ready: float = 0
    stable: str = ""
    preview: str = ""
    lag: float | None = None
    late: int = 0
    shift: int = 0
    done: bool = False


def displays(log):
    cfg = log["config"]
    if not log["paced"] or (
        cfg["chunk_ms"],
        cfg["commit_ms"],
        cfg["window_chunks"],
        cfg["segment_ms"],
        cfg["overlap_ms"],
        cfg["eviction"],
    ) != (200, 1000, 20, 24000, 8000, "fixed"):
        raise ValueError("Expected paced 200/1000 ms playback with a 24/8 s fixed window")
    base = ""
    state = Display()
    yield state
    for row in log["rows"]:
        text = base + row["text"]
        stable = base + row["stable"]
        if not text.startswith(stable) or not stable.startswith(state.stable):
            raise ValueError("Committed text changed")
        if row["ready_ms"] < state.ready:
            raise ValueError("Nonmonotonic event time")
        if row["final"]:
            base = text
        lag, late, shift = state.lag, state.late, state.shift
        if row["stats"]:
            lag = row["ready_ms"] - row["end_ms"]
            late += int(lag > 200 and row["end_ms"] % 200 == 0)
        if row["handoff"]:
            if row["handoff"]["retained_windows"] != 2:
                raise ValueError("Unexpected overlap")
            shift += 1
        state = Display(
            row["ready_ms"],
            stable,
            text[len(stable) :],
            lag,
            late,
            shift,
            row["final"] and not row["handoff"],
        )
        yield state


@lru_cache
def font(size, style="cn"):
    from PIL import ImageFont

    family, index = {
        "cn": ("Hiragino Sans GB.ttc", 0),
        "bold": ("Hiragino Sans GB.ttc", 2),
        "latin": ("Avenir Next.ttc", 2),
        "heavy": ("Avenir Next.ttc", 0),
        "mono": ("Menlo.ttc", 0),
        "clock": ("Menlo.ttc", 1),
    }[style]
    return ImageFont.truetype(str(FONTS / family), size, index)


def label(draw, pos, text, size, color, style="cn", anchor="lm"):
    draw.text(pos, text, font=font(size, style), fill=color, anchor=anchor)


def stamp(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


@lru_cache(maxsize=4096)
def width(text):
    return font(53).getlength(text)


def wrap(text):
    """Wrap in reading order without reflowing the entire previous paragraph."""
    rows, current, length = [], "", 0
    for word in re.findall(r"[a-zA-Z0-9]+|.", text, re.S):
        size = width(word)
        if current and (
            length + size > 1300 and word not in "。，“”！？；、：,.!? " or word == "\n"
        ):
            rows.append(current)
            current, length = "", 0
        current += word
        length += size
    rows.append(current)
    return rows


def background(source, duration):
    from PIL import Image, ImageDraw

    y, x = np.mgrid[:H, :W].astype(np.float32)
    glow = np.exp(-((x - 1300) ** 2 + (y + 150) ** 2) / 390000)
    rgb = np.array([8, 16, 29], dtype=np.float32) + glow[:, :, None] * [10, 23, 44]
    frame = Image.fromarray(rgb.astype("uint8"))
    draw = ImageDraw.Draw(frame)
    for i, height in enumerate([12, 29, 52, 23, 39, 17]):
        left = 76 + 10 * i
        draw.rounded_rectangle((left, 73 - height // 2, left + 5, 73 + height // 2), 3, fill=MINT)
    label(draw, (153, 73), "Qwen ASR StreamKit", 37, WHITE, "heavy")
    draw.line((555, 53, 555, 93), fill=BORDER, width=2)
    label(draw, (584, 75), "Qwen3-ASR 0.6B   /   M4   /   MLX INT8", 24, MUTED, "latin")
    label(draw, (1522, 75), f"/ {stamp(math.ceil(duration))}", 30, FAINT, "mono", "rm")

    draw.rounded_rectangle((70, 138, 1530, 574), radius=28, fill=PANEL, outline=BORDER, width=2)
    label(draw, (116, 190), "实时转写", 28, WHITE, "bold")
    for x, text, color in [(1146, "已确认", WHITE), (1304, "预览可修改", MINT)]:
        draw.ellipse((x - 7, 182, x + 7, 196), fill=color)
        label(draw, (x + 21, 190), text, 24, color)
    draw.line((116, 228, 1484, 228), fill=BORDER, width=1)

    label(draw, (79, 634), "音频窗口", 27, WHITE, "bold")
    label(draw, (210, 635), "24 s", 25, MUTED, "latin")
    draw.line((1146, 621, 1146, 775), fill=BORDER, width=2)
    label(draw, (1200, 634), "本轮返回延迟", 25, MUTED)
    draw.line((78, 811, 1522, 811), fill=BORDER, width=2)
    audio = "李沐《注意力机制》" if source == "lecture" else "Google FLEURS · 普通话  /  CC BY 4.0"
    label(draw, (78, 853), f"音频  /  {audio}", 23, MUTED)
    label(
        draw,
        (1522, 853),
        "200 ms 预览     /     1000 ms 确认     /     8 s 重叠",
        23,
        MUTED,
        "cn",
        "rm",
    )
    return frame


def add_text(frame, state, scroll):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(frame)
    lines = wrap(state.stable + state.preview)
    scroll = max(scroll, len(lines) - 4)
    shown = lines[scroll:]
    if len(shown) > 4 or not shown:
        raise ValueError("Caption overflow")
    offset = sum(len(line) for line in lines[:scroll])
    if not state.stable and not state.preview:
        label(draw, (116, 399), "正在接收音频…", 43, FAINT)
    for i, line in enumerate(shown):
        y = 403 + (i - (3 if scroll else len(shown) - 1) / 2) * 79
        split = min(len(line), max(0, len(state.stable) - offset))
        old, new = line[:split], line[split:]
        color = "#A2B2C9" if i == 0 and (scroll or len(shown) == 4) else WHITE
        label(draw, (116, y), old, 53, color)
        x = 116 + width(old)
        label(draw, (x, y), new, 53, MINT)
        end = x + width(new)
        if end > 1490:
            raise ValueError(f"Caption line too long at {state.ready}")
        if new:
            draw.rounded_rectangle((x, y + 34, end, y + 36), 1, fill="#347F70")
        if i == len(shown) - 1 and not state.done and line:
            draw.rounded_rectangle((end + 7, y - 26, end + 10, y + 25), 2, fill=MINT)
        offset += len(line)

    badge = "转写完成" if state.done else "原速回放"
    draw.ellipse((1114, 68, 1128, 82), fill=MINT)
    label(draw, (1142, 75), badge, 24, MINT)
    if state.shift:
        label(
            draw,
            (1092, 634),
            f"第 {state.shift + 1} 窗   /   蓝色为保留的 8 秒",
            23,
            SKY,
            anchor="rm",
        )
    else:
        label(draw, (1092, 634), "第 1 窗", 23, MUTED, anchor="rm")
    hot = state.lag is not None and state.lag > 200
    timing = f"{state.lag:.0f}" if state.lag is not None else "—"
    label(draw, (1332, 708), timing, 70, ORANGE if hot else WHITE, "heavy", "rm")
    label(draw, (1350, 720), "ms", 29, MUTED, "latin")
    label(draw, (1200, 774), f"超过 200 ms    {state.late} 次", 22, ORANGE if hot else MUTED)
    return scroll


def signal(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected 16 kHz PCM16 mono")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
    # 252 amplitude bars per 24 s window, aligned to the original sample clock.
    cuts = np.arange(0, len(pcm), 16000 * 24 / 252).astype(int)
    peak = np.maximum.reduceat(np.abs(pcm), cuts)
    heights = np.round(46 * np.minimum(1, peak / max(1, np.percentile(peak, 99))) ** 0.55)
    return len(pcm) / 16000, heights.astype(int)


def wave_layer(heights, shift):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (1009, 103), "#08101D")
    draw = ImageDraw.Draw(im)
    for i, h in enumerate(heights[168 * shift : 168 * shift + 252]):
        color = SKY if shift and i < 84 else MINT
        draw.rounded_rectangle((4 * i, 50 - max(1, h), 4 * i + 2, 50 + max(1, h)), 1, fill=color)
    return im


def frames(log, path):
    from PIL import ImageDraw

    duration, heights = signal(path)
    if abs(log["rows"][-1]["end_ms"] - duration * 1000) > 0.001:
        raise ValueError("Recording and trace lengths differ")
    states = list(displays(log))
    if not states[-1].done:
        raise ValueError("Unfinished stream")
    fixed = background(path.stem, duration)
    index, scroll, shift, clock = -1, 0, -1, -1
    for tick in range(math.ceil((states[-1].ready / 1000 + 2) * FPS)):
        now = tick / FPS
        audio_time = min(now, duration)
        if index + 1 < len(states) and states[index + 1].ready <= 1000 * now:
            while index + 1 < len(states) and states[index + 1].ready <= 1000 * now:
                index += 1
            state = states[index]
            canvas = fixed.copy()
            scroll = add_text(canvas, state, scroll)
            if state.shift != shift:
                shift = state.shift
                waveform = wave_layer(heights, shift)
            draw = ImageDraw.Draw(canvas)
            draw.line((80, 705, 1088, 705), fill=BORDER, width=2)
            for second in range(0, 25, 4):
                x = 80 + second * 42
                draw.line((x, 756, x, 762), fill=FAINT, width=2)
                label(draw, (x, 779), stamp(16 * shift + second), 19, FAINT, "mono", "mm")
            clock = -1
        if clock != int(now):
            clock = int(now)
            timed = canvas.copy()
            label(
                ImageDraw.Draw(timed),
                (1378, 75),
                stamp(min(now, math.ceil(duration))),
                31,
                WHITE,
                "clock",
                "rm",
            )
        frame = timed.copy()
        pos = min(1008, max(0, int((audio_time - 16 * shift) * 42)))
        if pos:
            frame.paste(waveform.crop((0, 0, pos, 103)), (80, 655))
        d = ImageDraw.Draw(frame)
        d.line((80 + pos, 654, 80 + pos, 755), fill=WHITE, width=3)
        d.rectangle((0, 0, round((W - 1) * audio_time / duration), 4), fill=MINT)
        yield frame


def level_audio(path, output):
    """Adjust demo playback per utterance. ASR runs on the unmodified input."""
    with wave.open(str(path), "rb") as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    sizes = (ROOT / f"{path.stem}-clips.tsv").read_text().splitlines()
    start = 0
    for item in sizes:
        stop = start + int(item.split()[1])
        clip = pcm[start:stop]
        power = np.mean(np.square(clip.reshape(-1, 320)), axis=1)
        active = power[power > power.max() * 0.0025]
        if active.size:
            clip *= 0.14 / np.sqrt(active.mean())
            # Round off rare peaks while preserving ordinary speech after gain.
            peaks = np.abs(clip) > 0.5
            x = clip[peaks]
            clip[peaks] = np.sign(x) * (0.5 + 0.25 * np.tanh((np.abs(x) - 0.5) / 0.25))
        start = stop
    if start != len(pcm):
        raise ValueError("Recording and manifest have different lengths")
    with wave.open(str(output), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="preview200")
    parser.add_argument("--source", choices=("fleurs", "fleurs2", "lecture"), default="fleurs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--still", type=float, help="Render only a single frame at this second")
    args = parser.parse_args()
    data = ROOT / "data"
    log = json.loads((data / "timing" / args.tag / f"{args.source}-200.json").read_text())
    path = data / f"{args.source}.wav"
    if args.output is None:
        ext = "png" if args.still is not None else "mp4"
        args.output = ROOT / "results/realtime" / args.tag / f"{args.source}-demo.{ext}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        for n, frame in enumerate(frames(log, path)):
            if n >= args.still * FPS:
                frame.save(args.output)
                return
        parser.error("Frame outside replay")
    with tempfile.TemporaryDirectory() as folder:
        playback = path
        if args.source != "lecture":
            playback = Path(folder) / "playback.wav"
            level_audio(path, playback)
        encode(args, log, path, playback)


def encode(args, log, path, playback):
    from imageio_ffmpeg import get_ffmpeg_exe

    attribution = (
        "Mu Li, Attention Mechanism, https://www.bilibili.com/video/BV1264y1i7R1?p=1"
        if args.source == "lecture"
        else "Google FLEURS, cmn_hans_cn test, https://huggingface.co/datasets/google/fleurs "
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ "
        "Converted, concatenated and loudness-normalized with ASR overlay."
    )
    command = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(playback),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-af",
        "aresample=48000,apad",
        "-shortest",
        "-metadata",
        "title=Qwen ASR StreamKit • M4 流式识别实测",
        "-metadata",
        f"comment={attribution}",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for n, frame in enumerate(frames(log, path)):
                proc.stdin.write(frame.tobytes())
                if n % (30 * FPS) == 0:
                    print(f"{n // FPS} s", flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    main()
