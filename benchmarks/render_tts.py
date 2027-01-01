"""Render a local M4 interpretation replay from the measured browser and PCM clocks."""

import argparse
import bisect
import csv
import hashlib
import json
import math
import re
import subprocess
import wave
from functools import cached_property, lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1600, 900, 24
NAVY, PANEL, LINE = "#0B121B", "#131F2D", "#2A3949"
WHITE, MUTED, DIM = "#F3F6FA", "#A8BACC", "#7991A8"
MINT, APRICOT, RED = "#66E7CB", "#FFC079", "#FF8D80"
FONTS = Path("/System/Library/Fonts")
LANG = {
    "en": "英语",
    "ja": "日语",
    "zh": "中文",
    "de": "德语",
    "fr": "法语",
    "ko": "韩语",
    "es": "西班牙语",
}


@lru_cache
def font(size, family="cn"):
    if family in ("cn", "bold"):
        ping = next(
            Path("/System/Library/AssetsV2").glob(
                "com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"
            ),
            None,
        )
        path, index = (
            (ping, 11 if family == "bold" else 7) if ping else (FONTS / "STHeiti Medium.ttc", 0)
        )
    elif family == "ja":
        path, index = next(FONTS.glob("*シック W5.ttc")), 0
    elif family == "mono":
        path, index = FONTS / "Menlo.ttc", 0
    else:
        path, index = FONTS / "Avenir Next.ttc", {"en": 2, "title": 0, "latin": 5}[family]
    return ImageFont.truetype(str(path), size, index=index)


def label(d, x, y, value, size=22, color=WHITE, family="cn", anchor="lm"):
    face = font(size, family)
    d.text((x, y), value, font=face, anchor=anchor, fill=color)
    return x + face.getlength(value)


def rule(d, x, y, end, color=LINE):
    d.line((x, y, end, y), fill=color, width=2)


def clock(t):
    s = max(0, int(t / 1000))
    return f"{s // 60:02d}:{s % 60:02d}"


def metric(d, x, y, name, value, unit, accent, desc):
    label(d, x, y, name, 23, MUTED)
    x2 = label(d, x - 2, y + 62, value, 59, accent, "en")
    label(d, x2 + 12, y + 72, unit, 24, accent, "latin")
    label(d, x, y + 107, desc, 20, MUTED)


def backdrop():
    image = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(image)
    for i, h in enumerate([12, 26, 44, 21, 35, 16]):
        x = 67 + 9 * i
        d.rounded_rectangle((x, 66 - h / 2, x + 5, 66 + h / 2), radius=3, fill=MINT)
    label(d, 136, 65, "VoxStreamKit", 36, WHITE, "title")
    d.line((407, 48, 407, 85), fill=LINE, width=2)
    label(d, 435, 66, "实时同传实测", 28, WHITE, "bold")
    label(d, 642, 66, "Apple M4", 24, MUTED, "en")
    rule(d, 68, 122, 1532)
    d.rounded_rectangle((1148, 159, 1532, 683), radius=25, fill=PANEL)
    for y in (334, 501):
        rule(d, 1186, y, 1494)
    d.ellipse((72, 177, 86, 191), fill=MINT)
    label(d, 101, 184, "原声转写", 25, MINT, "bold")
    label(d, 245, 184, "普通话", 22, MUTED)
    label(d, 1074, 184, "浅绿色为预览", 21, MUTED, "cn", "rm")
    rule(d, 68, 397, 1082)
    d.ellipse((72, 447, 86, 461), fill=APRICOT)
    label(d, 101, 454, "同步译音", 25, APRICOT, "bold")
    rule(d, 68, 721, 1532)
    label(d, 69, 780, "原声", 21, MINT)
    label(d, 69, 836, "译音", 21, APRICOT)
    return image


@lru_cache(maxsize=1500)
def lines(text, size, family, width):
    face = font(size, family)
    # Keep Western words intact, allow CJK line breaks, and never clip a word.
    result, line = [], ""
    for token in re.findall(r"(?:[A-Za-z0-9’'\-]+|.)[，、。！？」』,.;:?!…]* *", text):
        for part in [token] if face.getlength(token) <= width else list(token):
            if line and face.getlength(line + part) > width:
                result.append(line)
                line = ""
            line += part
    return result + [line]


def caption(d, text, target):
    family = "ja" if target == "ja" else "bold" if target in ("zh", "ko") else "en"
    if family == "en" and re.search(r"[\u3400-\u9fff]", text):
        family = "bold"
    size = 46 if family == "en" else 43
    while size > 18:
        parts = lines(text, size, family, 1000)
        if len(parts) <= 3 and (len(parts) == 1 or len(parts[-1].strip()) >= 4):
            break
        size -= 2
    parts = lines(text, size, family, 1000)
    for i, line in enumerate(parts):
        label(d, 69, 527 + i * (size + 13), line, size, WHITE, family)


def original(d, stable, preview):
    # All lines refer to characters that were public in that ASR response.
    if not stable and not preview:
        label(d, 70, 273, "正在接收原声…", 39, MUTED)
        return
    text = (stable + preview)[-72:]
    # Start near a phrase boundary while keeping the most recent two lines.
    candidates = [0] + [
        m.end() for m in re.finditer("[。？！；，]", text) if len(text) - m.end() >= 21
    ]
    for start in candidates:
        parts = lines(text[start:], 38, "cn", 1002)
        if len(parts) <= 2:
            break
    parts = parts[-2:]
    offset = sum(map(len, parts)) - len(preview)
    for i, line in enumerate(parts):
        n = max(0, min(offset, len(line)))
        x = label(d, 68, 265 + i * 64, line[:n], 38, WHITE)
        label(d, x, 265 + i * 64, line[n:], 38, MINT)
        offset -= len(line)


def waveform(path, n, accent):
    with wave.open(str(path)) as f:
        assert f.getnchannels() == 1 and f.getsampwidth() == 2
        data = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)
        rate = f.getframerate()
    # Round each boundary on the actual audio clock. At 16 kHz / 24 fps a
    # fixed 666-sample hop drifts by 180 ms over three minutes.
    edges = np.arange(n, dtype=np.int64) * rate // FPS
    a = np.sqrt(np.add.reduceat(data**2, edges) / np.diff(edges, append=len(data)))
    bars = np.clip((a / max(1, np.percentile(a, 98))) ** 0.62, 0, 1) * 22
    out = Image.new("RGB", (n * 4 + 1400, 48), NAVY)
    d = ImageDraw.Draw(out)
    for i, height in enumerate(bars):
        x = 1392 + 4 * i
        d.line((x, 24 - height, x, 24 + height), width=2, fill=accent if height > 1 else LINE)
    return out


def samples(path):
    with wave.open(str(path)) as f:
        return math.ceil(f.getnframes() * FPS / f.getframerate())


class Replay:
    def __init__(self, folder, wav, credit="", from_confirmation=False, manifest=None):
        self.credit = credit
        self.from_confirmation = from_confirmation
        r = self.run = json.loads((folder / "run.json").read_text())
        self.metrics = json.loads((folder / "summary.json").read_text())
        self.audio = folder / "playback.wav"
        self.initial = r.get("initial", "en")
        self.duration = r["rounds"][-1]["end"]
        source_frames, audio_frames = samples(wav), samples(self.audio)
        self.source = waveform(wav, source_frames, MINT)
        self.target = waveform(self.audio, audio_frames, APRICOT)
        self.labels = []
        self.label_times = []
        if manifest:
            items = json.loads(manifest.read_text(encoding="utf-8"))
            with wave.open(str(wav)) as stream:
                previous = 0
                for i, item in enumerate(items, 1):
                    a, b = (
                        round(item[key] * stream.getframerate() / 1000)
                        for key in ("start_ms", "end_ms")
                    )
                    if not previous <= a < b <= stream.getnframes():
                        raise ValueError(f"Invalid time range in clip {i}")
                    stream.setpos(a)
                    if hashlib.sha256(stream.readframes(b - a)).hexdigest() != item["pcm_sha256"]:
                        raise ValueError(f"Recording mismatch in clip {i}")
                    previous = b
                    name = item.get("author", "真人朗读")
                    self.labels.append(f"{i:02d} / {len(items):02d}     ·     {name}")
                    self.label_times.append(item["start_ms"])
        # Keep the source, actual audio, late subtitle updates and final page
        # transition on the same clock. Never stretch a waveform over a tail.
        self.translated = max((m["end"] - r["start"] for m in r["mt"]), default=0)
        self.completed = max(
            max(source_frames, audio_frames) * 1000 / FPS,
            r.get("completed", {}).get("at", r["start"]) - r["start"],
            self.translated,
        )
        self.frames = math.ceil((self.completed + 800) * FPS / 1000)
        self.base = backdrop()
        self.voices = r.get("speakers", [])
        if self.voices:
            draw = ImageDraw.Draw(self.base)
            draw.rounded_rectangle((798, 42, 995, 90), radius=24, fill="#352C26")
            label(draw, 896, 66, "AI 合成译音", 23, APRICOT, "bold", "mm")
        self.switches = [(x["at"] - r["start"], x["target"]) for x in r["switches"]]
        self.arrivals = [a["at"] - r["start"] for a in r["rounds"]]
        # Some traces only have a boolean done event. Do not reveal the
        # pending suffix before the last observed confirmation or commit.
        self.final_at = (
            r.get("inputDone", max(r["rounds"][-1]["at"], r["commits"][-1]["at"])) - r["start"]
        )
        self.times = np.array([a["at"] - a["due"] for a in r["rounds"]])
        self.late = np.cumsum(self.times > 200)
        with (folder / "speech.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.clips = []
        self.spoken_by = {}
        self.prepared = {}
        for row, c in zip(rows, r["commits"], strict=True):
            assert int(row["source_start"]) == c["start"]
            if row.get("started_playback") != "1":
                continue
            if row.get("live_voice") == "1":
                self.spoken_by[c["start"]] = int(row["speaker"])
            early = float(row.get("pcm_ready_before_commit_ms") or 0)
            if early > 0:
                self.prepared[c["start"]] = early
            at = float(row["commit_ms"]) + float(row["play_ms"])
            end = min(
                [float(row.get("scheduled_end_ms") or "inf")]
                + [
                    s["at"] - r["start"]
                    for s in r["switches"]
                    if s["at"] - r["start"] > at and s.get("keep") != c["start"]
                ]
            )
            # The last phrase can be promoted only by the final event. Keep
            # the sound and subtitle even if its confirmation is unobserved.
            wait = row.get("confirmed_to_play_ms") if from_confirmation else row["play_ms"]
            self.clips.append((at, end, c, float(wait or "nan")))
        self.starts = [x[0] for x in self.clips]
        self.wait = np.array([x[3] for x in self.clips])
        self.cached = None

    def frame(self, n):
        if n >= self.frames:
            return self.finish
        ms = n * 1000 / FPS
        idx = bisect.bisect_right(self.arrivals, ms) - 1
        j = bisect.bisect_right(self.starts, ms) - 1
        switch, target = next(
            ((t, lang) for t, lang in reversed(self.switches) if ms >= t), (0, self.initial)
        )
        active = j >= 0 and (self.starts[j] >= switch or ms < self.clips[j][1])
        playing = active and ms < self.clips[j][1]
        ready = j < 0 and bool(self.clips) and ms >= self.clips[0][2]["at"] - self.run["start"]
        phase = "全部完成" if ms >= self.completed else ""
        if not phase and ms >= self.final_at:
            phase = "正在完成翻译" if ms < self.translated else "正在播完译文"
        clip = max(0, bisect.bisect_right(self.label_times, ms) - 1)
        turn = next((e for e in reversed(self.voices) if e["at"] - self.run["start"] <= ms), None)
        speaker = turn["index"] if turn else 0
        key = (idx, j, switch, playing, ready, phase, clip, speaker)
        if self.cached != key:
            self.current = self.draw(idx, j, active, playing, target, phase, ready)
            if self.voices:
                draw = ImageDraw.Draw(self.current)
                status = f"说话人 {speaker:02d}" if speaker else "采集音色中"
                if ms >= self.duration:
                    status = "输入已结束"
                draw.rounded_rectangle((339, 162, 490, 205), radius=20, fill="#1B3136")
                label(draw, 415, 184, status, 20, MINT, "bold", "mm")
            if self.labels:
                label(
                    ImageDraw.Draw(self.current),
                    696 if self.voices else 600,
                    184,
                    self.labels[clip],
                    21,
                    MINT,
                    "cn",
                    "mm",
                )
            self.cached = key
        image = self.current.copy()
        d = ImageDraw.Draw(image)
        label(
            d,
            1531,
            66,
            clock(min(ms, self.completed)) + " / " + clock(self.completed),
            26,
            WHITE,
            "mono",
            "rm",
        )
        for w, y in [(self.source, 756), (self.target, 812)]:
            x = 4 * n
            if x < w.width:
                image.paste(w.crop((x, 0, min(x + 1396, w.width), 48)), (135, y))
        d.line((1531, 752, 1531, 860), fill=WHITE, width=2)
        for t, _ in self.switches:
            x = 1531 - round(4 * FPS * (ms - t) / 1000)
            if 135 <= x <= 1531:
                d.line((x, 750, x, 860), fill=DIM, width=2)
        rule(d, 68, 122, 68 + 1464 * min(1, ms / self.completed), MINT)
        return image

    def draw(self, idx, j, active, playing, target, phase, ready):
        image = self.base.copy()
        d = ImageDraw.Draw(image)
        mode = phase or f"中文  →  {LANG[target]}"
        d.rounded_rectangle((1030, 37, 1248, 94), radius=28, fill="#1B3136")
        label(d, 1139, 65, mode, 24, MINT, "bold", "mm")
        stable = preview = ""
        if phase:
            stable = self.run["final"]
        elif idx >= 0:
            row = self.run["rounds"][idx]
            stable, preview = row["stable"], row["preview"]
        original(d, stable, preview)
        spoken = self.clips[j][2]["language"] if active else target
        label(d, 245, 454, LANG[spoken], 22, MUTED)
        if active:
            _, _, c, _ = self.clips[j]
            if self.voices:
                voice = self.spoken_by.get(c["start"])
                voice_label = f"说话人 {voice:02d}" if voice else "预设音色"
                d.rounded_rectangle((339, 432, 490, 475), radius=20, fill="#352C26")
                label(d, 415, 454, voice_label, 20, APRICOT, "bold", "mm")
            name = "正在播放" if playing else "已播放"
            if plan := c.get("plan"):
                unit = "字" if spoken in ("zh", "ja", "ko") else "词"
                name = f"精简目标 {plan['budget']} {unit}   ·   " + name
            if (early := self.prepared.get(c["start"])) and not self.voices:
                name = f"首包提前 {early:.0f} ms   ·   " + name
            label(d, 1074, 454, name, 21, APRICOT if playing else MUTED, "cn", "rm")
            caption(d, c["text"], c["language"])
        elif ready:
            label(d, 1074, 454, "正在准备译音", 21, APRICOT, "cn", "rm")
            caption(d, self.clips[0][2]["text"], target)
        else:
            label(d, 70, 544, "正在听取首句…" if j < 0 else "已切换语言，等待新译音…", 36, MUTED)
        lag = self.times[idx] if idx >= 0 else None
        metric(
            d,
            1186,
            200,
            "识别返回",
            f"{lag:.0f}" if lag is not None else "—",
            "ms",
            RED if lag and lag > 200 else MINT,
            f"第 {idx + 1} 轮   /   超时 {self.late[idx] if idx >= 0 else 0} 轮",
        )
        wait = self.wait[j] if active and np.isfinite(self.wait[j]) else None
        metric(
            d,
            1186,
            367,
            "本段起播等待",
            f"{wait / 1000:.3f}" if wait is not None else "—",
            "s",
            RED if wait and wait > 2000 else APRICOT,
            "原文末字确认至起播" if self.from_confirmation else "译文提交至起播",
        )
        waits = self.wait[: j + 1]
        waits = waits[np.isfinite(waits)]
        p95 = np.percentile(waits, 95, method="inverted_cdf") if waits.size else None
        metric(
            d,
            1186,
            539,
            "累计起播 P95",
            f"{p95 / 1000:.3f}" if p95 is not None else "—",
            "s",
            WHITE,
            f"最近秩   /   已计入 {len(waits)} 段",
        )
        return image

    @cached_property
    def finish(self):
        m = self.metrics
        image = Image.new("RGB", (W, H), NAVY)
        image.paste(self.base.crop((0, 0, W, 138)), (0, 0))
        d = ImageDraw.Draw(image)
        label(d, 1530, 65, "测试结果", 26, MINT, "bold", "rm")
        title = "三分钟同传回放" if self.duration == 180000 else "同传回放"
        if self.voices:
            title = f"自动跟随 {len(set(self.spoken_by.values()))} 位说话人"
            label(
                d,
                1530,
                302,
                f"使用原声音色  {len(self.spoken_by)} / {len(self.clips)} 句",
                25,
                APRICOT,
                "cn",
                "rm",
            )
        label(d, 70, 229, title, 56, WHITE, "bold")
        route = " → ".join([LANG[self.initial], *(LANG[lang] for _, lang in self.switches)])
        label(
            d,
            70,
            304,
            f"普通话输入   /   {route}     ·     200 ms 预览     ·     1 秒确认",
            27,
            MUTED,
        )
        raw = m["tts"]
        submitted = len(self.run["commits"])
        started = len(self.clips)
        if submitted != started:
            label(
                d,
                1530,
                231,
                f"提交 {submitted} 段   ·   起播 {started} 段   ·   "
                f"未起播 {submitted - started} 段",
                25,
                MUTED,
                "cn",
                "rm",
            )
        count = int(np.isfinite(self.wait).sum())
        over = int((self.wait > 2000).sum())
        primary, secondary = "play_ms", "confirmed_to_play_ms"
        if self.from_confirmation:
            primary, secondary = secondary, primary
        cards = [
            (
                "原文确认到起播 P95" if self.from_confirmation else "起播等待 P95",
                f"{raw[primary]['p95_nearest_rank'] / 1000:.3f}",
                "s",
                APRICOT,
                f"最近秩   ·   {count - over}/{count} 段在 2 秒内",
            ),
            (
                "识别每轮 P95",
                f"{m['asr_return_ms']['p95']:.1f}",
                "ms",
                MINT,
                "包含排队、计算与回传",
            ),
            (
                "识别超时率",
                f"{100 * m['over_200_ms'] / len(self.times):.2f}",
                "%",
                MINT,
                f"超过 200 ms   ·   {m['over_200_ms']}/{len(self.times)} 轮",
            ),
        ]
        if "cer" in m:
            cer = m["cer"]
            cards.insert(
                0,
                (
                    "识别字错率 CER",
                    f"{cer['cer']:.2f}",
                    "%",
                    WHITE,
                    f"{cer['errors']} 次编辑   ·   {cer['chars']} 个参考字符",
                ),
            )
        width = (1463 - 24 * (len(cards) - 1)) // len(cards)
        for i, (name, value, unit, color, desc) in enumerate(cards):
            x = 69 + i * (width + 24)
            d.rounded_rectangle((x, 387, x + width, 624), radius=22, fill=PANEL)
            metric(d, x + 26, 444, name, value, unit, color, desc)
        label(
            d,
            70,
            697,
            ("译文提交到起播" if self.from_confirmation else "分句确认到起播")
            + f" P95（最近秩）   {raw[secondary]['p95_nearest_rank'] / 1000:.3f} 秒"
            f"      /      起播后播完   {raw['uninterrupted_sentences']}/{started} 段"
            f"      /      平均倍速   {raw['scheduled_tempo']:.2f}×",
            26,
            WHITE,
        )
        rule(d, 68, 770, 1532)
        label(d, 70, 824, "按浏览器实测时间与音频重放    ·    不含扬声器硬件延迟", 22, MUTED)
        label(d, 1530, 824, self.credit or "VoxStreamKit", 22, WHITE, "cn", "rm")
        return image


def encode(replay, source, out, *, summary=True, lossless_tracks=False):
    frames = replay.frames + (FPS * 6 if summary else 0)
    # The default mix spans the end card. Lossless tracks must retain the
    # original sample count, rate and levels, including any trailing silence.
    if lossless_tracks:
        if __package__:
            from .score_tts import verify_input
        else:
            from score_tts import verify_input
        verify_input(source, replay.run)
    pad = f"apad=whole_len={frames * 48000 // FPS}"
    inputs = (
        "[1:a]aresample=48000,acompressor=threshold=0.013:ratio=3.5:attack=3:release=180:makeup=11,"
        f"{pad}[bed];[2:a]aresample=48000,{pad},asplit[key][voice];"
        if lossless_tracks
        else "[1:a]aresample=48000,acompressor=threshold=0.15:ratio=2:"
        "attack=5:release=120:makeup=2.9,"
        f"{pad},asplit[orig][bed];[2:a]aresample=48000,{pad},asplit=3[tts][key][voice];"
    )
    fx = (
        inputs + "[bed][key]sidechaincompress=threshold=0.006:ratio=8:attack=6:release=350[low];"
        "[low]volume=0.68[bg];[voice]volume=1.8[fg];"
        "[bg][fg]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.9:level=false:latency=true[mix]"
    )
    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(source),
        "-i",
        str(replay.audio),
        "-filter_complex",
        fx,
        "-map",
        "0:v",
        "-map",
        "[mix]",
        "-map",
        "2:a:0" if lossless_tracks else "[tts]",
        "-map",
        "1:a:0" if lossless_tracks else "[orig]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-g",
        str(2 * FPS),
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:a:0",
        "aac",
        "-b:a:0",
        "128k",
        "-ac:a:0",
        "1",
        "-ar:a:0",
        "48000",
        *(
            ["-c:a:1", "alac", "-c:a:2", "alac"]
            if lossless_tracks
            else ["-c:a:1", "aac", "-c:a:2", "aac", "-b:a:1", "128k", "-b:a:2", "128k"]
        ),
        "-disposition:a:0",
        "default",
        "-disposition:a:1",
        "0",
        "-disposition:a:2",
        "0",
        "-metadata:s:a:0",
        "handler_name=原声与同传",
        "-metadata:s:a:1",
        "handler_name=仅译音",
        "-metadata:s:a:2",
        "handler_name=仅原声",
        "-metadata:s:a:2",
        "language=zho",
        "-metadata",
        "title=VoxStreamKit · M4 实时同传测试",
        "-metadata",
        f"comment={replay.credit}",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for n in range(frames):
            proc.stdin.write(replay.frame(n).tobytes())
            if n % (FPS * 30) == 0:
                print(n // FPS, "s", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--credit", default="", help="Source attribution in the end card")
    parser.add_argument("--manifest", type=Path, help="Show source clips after checking their PCM")
    parser.add_argument(
        "--lossless-tracks",
        action="store_true",
        help="Require a WebSocket PCM match and embed the two unmodified WAVs as ALAC",
    )
    parser.add_argument(
        "--no-summary", action="store_true", help="End after the last spoken phrase"
    )
    parser.add_argument(
        "--from-confirmation",
        action="store_true",
        help="Time playback from the last stable source character",
    )
    parser.add_argument(
        "--still", type=float, help="Save one PNG frame at the specified time in seconds"
    )
    args = parser.parse_args()
    replay = Replay(args.folder, args.source, args.credit, args.from_confirmation, args.manifest)
    if args.still is not None:
        replay.frame(round(args.still * FPS)).save(args.output)
    else:
        encode(
            replay,
            args.source,
            args.output,
            summary=not args.no_summary,
            lossless_tracks=args.lossless_tracks,
        )
