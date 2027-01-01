"""A listening reel. Use the first complete excerpt per source, followed by live PCM."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import wave
from itertools import groupby
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .compare import normalize
from .edges import align
from .render_tts import (
    APRICOT,
    FPS,
    LANG,
    LINE,
    MINT,
    MUTED,
    NAVY,
    PANEL,
    WHITE,
    H,
    W,
    backdrop,
    label,
    lines,
)
from .score_speakers import audio
from .score_tts import verify_input

RATE = 48000
STEP = RATE // FPS
LEFT = 105
RIGHT = W - LEFT


def pairs(folder, source, manifest):
    run = json.loads((folder / "run.json").read_text())
    verify_input(source, run)
    original, rate = audio(source)
    translated, output_rate = audio(folder / "playback.wav")
    if rate != 16000 or output_rate != RATE:
        raise ValueError("Expected 16 kHz input and 48 kHz playback")
    with (folder / "speech.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    text = run["final"].encode("utf-16-le")
    ref = normalize("".join(m["text"] for m in manifest))
    mapping, _ = align(ref, normalize(run["final"]))

    def pos(n):
        return mapping[len(normalize(text[: 2 * n].decode("utf-16-le")))]

    start = 0
    for _, group in groupby(manifest, key=lambda item: item["cid"]):
        clips = list(group)
        clip = clips[0]
        end = start + len(normalize(clip["text"]))
        items = [
            (i, c, r)
            for i, (c, r) in enumerate(zip(run["commits"], rows, strict=True), 1)
            if r.get("played_fully") == "1" and pos(c["start"]) < end and pos(c["end"]) > start
        ]
        if not items or pos(items[0][1]["start"]) != start or pos(items[-1][1]["end"]) != end:
            raise ValueError("Selected audio does not align with complete spoken sentences")
        first, last = items[0][-1], items[-1][-1]
        a = round((float(first["commit_ms"]) + float(first["play_ms"])) * RATE / 1000)
        b = round(float(last["scheduled_end_ms"]) * RATE / 1000)
        left, right = (round(clip[k] * 16) for k in ("start_ms", "end_ms"))
        segment = original[left:right]
        if hashlib.sha256(segment.tobytes()).hexdigest() != clip["pcm_sha256"]:
            raise ValueError("Source excerpt checksum mismatch")
        (speaker,) = {r["speaker"] for _, _, r in items if r.get("live_voice") == "1"}
        (language,) = {c["language"] for _, c, _ in items}
        if any(r.get("live_voice") != "1" for _, _, r in items):
            raise ValueError("This excerpt did not use a live voice throughout")
        meta = dict(
            speaker=int(speaker),
            clip=clip["id"],
            author=clip["author"],
            source_ms=[clip["start_ms"], clip["end_ms"]],
            output_samples=[a, b],
            commits=[i for i, _, _ in items],
            language=language,
            original=clip["text"],
            translation=(" " if language == "en" else "").join(c["text"] for _, c, _ in items),
        )
        yield meta, segment, translated[a:b]
        start += sum(len(normalize(c["text"])) for c in clips)


def listen(pcm, source):
    if source:
        buf = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-f",
                "s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-i",
                "-",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                "-",
            ],
            input=pcm.tobytes(),
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        samples = np.frombuffer(buf, "<f4").copy()
    else:
        samples = pcm.astype(np.float32) / 32768
    # One constant gain per excerpt and a 5 ms edge fade. No tempo changes.
    gain = min(
        0.94 / max(1e-6, abs(samples).max()), 0.1 / max(1e-6, np.mean(samples * samples) ** 0.5)
    )
    samples *= gain
    ramp = np.linspace(0, 1, 240)
    samples[:240] *= ramp
    samples[-240:] *= ramp[::-1]
    return (samples * 32767).round().astype("<i2")


def card(meta, index, count, signals, phase):
    im = Image.new("RGB", (W, H), NAVY)
    im.paste(backdrop().crop((0, 0, 400, 118)), (0, 0))
    d = ImageDraw.Draw(im)
    d.line((410, 46, 410, 86), fill=LINE, width=2)
    label(d, 440, 66, "原声与同传对照", 30, WHITE, "bold")
    label(d, 706, 66, "Apple M4", 24, MUTED, "en")
    label(d, 1532, 66, f"{index:02d}  /  {count:02d}", 30, WHITE, "mono", "rm")
    for k in range(count):
        width = 1464 / count
        d.rounded_rectangle(
            (68 + int(k * width), 117, 68 + int((k + 1) * width) - 9, 122),
            2,
            fill=MINT if k < index else LINE,
        )
    label(d, 68, 177, f"说话人 {meta['speaker']:02d}", 36, WHITE, "bold")
    label(d, 306, 178, meta["author"], 28, MUTED)
    label(
        d, 1532, 178, "中文原声    →    " + LANG[meta["language"]] + "同传", 26, WHITE, "bold", "rm"
    )
    for i, (tag, accent, body, signal) in enumerate(
        zip(
            ["中文原声", "AI 合成译音"],
            [MINT, APRICOT],
            [meta["original"], meta["translation"]],
            signals,
            strict=True,
        )
    ):
        y = 225 + i * 296
        active = phase == i
        d.rounded_rectangle(
            (68, y, 1532, y + 270),
            25,
            fill=PANEL if active else "#101B28",
            outline=accent if active else LINE,
            width=3 if active else 2,
        )
        label(d, LEFT, y + 47, tag, 26, accent, "bold")
        label(
            d,
            RIGHT,
            y + 47,
            "正在播放" if active else "已播放" if phase > i else "即将播放",
            23,
            accent if active else MUTED,
            "bold",
            "rm",
        )
        family = "bold" if i == 0 else "ja" if meta["language"] == "ja" else "en"
        size = 41
        while size > 18:
            parts = lines(body, size, family, RIGHT - LEFT)
            if len(parts) * (size + 9) <= 136:
                break
            size -= 1
        for j, line in enumerate(parts):
            label(
                d,
                LEFT,
                y + 132 + (j - (len(parts) - 1) / 2) * (size + 9),
                line,
                size,
                WHITE if active else MUTED,
                family,
            )
        x = np.array_split(signal.astype(np.float32), 278)
        rms = np.array([np.mean(chunk * chunk) ** 0.5 for chunk in x])
        for j, height in enumerate((rms / max(1, np.quantile(rms, 0.95))) ** 0.6):
            amp = round(1 + 23 * min(1, height))
            d.line(
                (LEFT + 5 * j, y + 226 - amp, LEFT + 5 * j, y + 226 + amp),
                fill=accent if phase > i or active else "#4D5F74",
                width=3,
            )
    label(d, 68, 850, "每个来源选取首段    ·    先听原声，再听同一轮实测译音", 23, MUTED)
    label(d, 1532, 850, "本地评测    /    AI 合成", 22, APRICOT, "bold", "rm")
    return im


def render(entries, folder, output):
    timeline = []
    audio_parts = []
    frame = 0
    segments = []
    for i, (meta, original, translated) in enumerate(entries, 1):
        signals = [listen(original, True), listen(translated, False)]
        parts = []
        for phase, signal in enumerate(signals):
            lead = 10 if phase == 0 else 5
            length = math.ceil(len(signal) / STEP)
            tail = 12 if phase == 0 else 17
            n = lead + length + tail
            padded = np.pad(signal, (lead * STEP, (length + tail) * STEP - len(signal)))
            audio_parts.append(padded)
            parts.append(dict(start_frame=frame + lead, samples=len(signal)))
            frame += n
            timeline.append((card(meta, i, len(entries), signals, phase), phase, lead, length, n))
        segments.append(dict(**meta, sections=parts))
    (folder / "pairs.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2) + "\n")
    sound = folder / "pairs.wav"
    with wave.open(str(sound), "wb") as file:
        file.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        file.writeframes(np.concatenate(audio_parts).tobytes())
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(sound),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        "5",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=VoxStreamKit · 原声与 AI 同传对照",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for base, phase, lead, length, n in timeline:
            y = 225 + phase * 296 + 226
            dim = Image.blend(base, Image.new("RGB", (W, H), PANEL), 0.72)
            for j in range(n):
                image = base.copy()
                x = LEFT + round((RIGHT - LEFT) * min(1, max(0, (j - lead) / length)))
                if x < RIGHT:
                    image.paste(dim.crop((x, y - 28, RIGHT, y + 28)), (x, y - 28))
                ImageDraw.Draw(image).line((x, y - 30, x, y + 30), fill=WHITE, width=3)
                proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Reel encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(pairs(args.folder, args.source, json.loads(args.manifest.read_text())))
    render(data, args.folder, args.output)
