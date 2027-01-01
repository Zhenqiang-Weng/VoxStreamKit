"""Repeatable native replay on the local echo_replay.cjs fixtures. No devices."""

import argparse
import json
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

if __package__:
    from .native_report import split_sessions, summarize
else:
    from native_report import split_sessions, summarize

RATE = 48000


def read(path, rate=RATE):
    with wave.open(str(path)) as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (rate, 1, 2):
            raise ValueError(f"Expected {rate} Hz mono PCM16: {path}")
        return np.frombuffer(src.readframes(src.getnframes()), "<i2") / 32768.0


def write(path, data):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        out.writeframes(np.clip(np.rint(data * 32768), -32768, 32767).astype("<i2").tobytes())


def prepare(src, dst, turns):
    """Add the local voice 800 ms into playback. Never play either track."""
    near, far = [], []
    for turn in turns:
        i = turn["i"]
        a, b = read(src / f"near-{i}.wav"), read(src / f"far-{i}.wav")
        shift = RATE * 8 // 10
        n = max(shift + len(a), len(b)) + RATE * 2
        near.append(np.pad(a, (shift, n - shift - len(a))))
        far.append(np.pad(b, (0, n - len(b))))
    x, y = np.concatenate(near), np.concatenate(far)
    write(dst / "near.wav", x)
    write(dst / "far.wav", y)
    mic = x + np.random.default_rng(82313).uniform(-0.0007, 0.0007, len(x))
    for ms, gain in [(90, 0.22), (103, 0.072), (127, -0.035)]:
        d = ms * RATE // 1000
        mic[d:] += gain * y[:-d]
    write(dst / "overlap.wav", mic)


def summary(rows, turns):
    out = summarize(rows)
    text = [r["text"] for r in rows if r["type"] == "final"]

    def cleaned(line):
        return re.sub(r"[\W_]", "", line).casefold()

    out["texts"] = text
    out["matches"] = [cleaned(s) for s in text] == [cleaned(t["source"]) for t in turns]
    out["english_replays"] = sum(bool(re.search("[a-zA-Z]", s)) for s in text)
    out["translations_text"] = [r["text"] for r in rows if r["type"] == "translation"]
    return out


def replay(args, turns, metrics, tracks, paired):
    # Run the two files in independent sessions sharing resident weights.
    live = [args.bin / "vox-live"]
    if args.model:
        live.extend(["--model", args.model, "--wired-mib", str(args.wired_mib)])
        if args.m4:
            live.append("--m4")
    else:
        live.extend(["--port", str(args.port)])
    speak = paired and args.target
    if speak:
        live.extend(["--target", args.target, "--simulate-playback"])
        if args.model:
            live.extend(
                ["--translation-model", args.translation_model, "--tts-model", args.tts_model]
            )
    for label, mic, ref in tracks:
        live.extend(["--input", mic])
        if ref:
            live.extend(["--reference", ref])
        if speak:
            live.extend(["--output", args.out / f"{label}-translation.wav"])
    events = args.out / ("paired.jsonl" if paired else "unfiltered.jsonl")
    with events.open("x") as fp:
        subprocess.run(live, check=True, stdout=fp)
    with events.open() as fp:
        runs = split_sessions(json.loads(line) for line in fp)
    for (label, _, _), rows in zip(tracks, runs, strict=True):
        result = summary(rows, turns)
        metrics[label]["asr"] = result
        if speak:
            samples = len(read(args.out / f"{label}-translation.wav"))
            if (
                not samples
                or not samples == result["synthesized_frames"] == result["rendered_frames"]
            ):
                raise ValueError("Speech output did not drain")


def run(args, turns):
    dst = args.out
    dst.mkdir(parents=True, exist_ok=False)
    prepare(args.source, dst, turns)
    metrics = {}
    tracks = [
        ("bypass", args.source / "microphone.wav", None),
        ("speech", dst / "near.wav", None),
        ("cancel", args.source / "microphone.wav", args.source / "reference.wav"),
        ("overlap", dst / "overlap.wav", dst / "far.wav"),
    ]
    for label, mic, ref in tracks:
        dest = dst / (label + "-16.wav")
        cmd = [args.bin / "vox-audio", mic, dest]
        if ref:
            cmd.append(ref)
        metrics[label] = json.loads(subprocess.check_output(cmd))
    if args.port or args.model:
        replay(args, turns, metrics, tracks[:2], False)
        replay(args, turns, metrics, tracks[2:], True)
    original = read(dst / "speech-16.wav", 16000)
    filtered = read(dst / "overlap-16.wav", 16000)
    mask = np.abs(original) > 0.004
    metrics["overlap"]["speech_snr_db"] = round(
        10 * math.log10(np.mean(original[mask] ** 2) / np.mean((original - filtered)[mask] ** 2)), 2
    )
    for name in ("bypass", "cancel"):
        audio = read(dst / (name + "-16.wav"), 16000)
        residual = []
        for t in turns:
            samples = audio[(t["render"] + 90) * 16 : (t["end"] + 160) * 16]
            residual.append(round(10 * math.log10(np.mean(samples**2) + 1e-20), 2))
        metrics[name]["echo_dbfs"] = residual
    body = json.dumps(metrics, indent=2, ensure_ascii=False)
    (dst / "summary.json").write_text(body + "\n")
    print(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory produced by echo_replay.cjs simulate")
    parser.add_argument("out", type=Path, help="new directory for replay files and results")
    parser.add_argument("--bin", type=Path, default=Path("build/native"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--port", type=int, help="replay via vox-live and an API server on macOS")
    mode.add_argument("--model", type=Path, help="in-process native ASR model directory")
    parser.add_argument("--m4", action="store_true")
    parser.add_argument("--wired-mib", type=int, default=0)
    parser.add_argument("--target", help="also simulate translated speech for cancel and overlap")
    parser.add_argument("--translation-model", type=Path)
    parser.add_argument("--tts-model", type=Path)
    args = parser.parse_args()
    if (args.m4 or args.wired_mib) and not args.model:
        parser.error("--m4 and --wired-mib need --model")
    if args.target and not (args.port or args.model):
        parser.error("--target needs --port or --model")
    if (args.translation_model or args.tts_model or (args.model and args.target)) and not all(
        [args.model, args.target, args.translation_model, args.tts_model]
    ):
        parser.error("native speech needs --model, --target, --translation-model and --tts-model")
    timeline = json.loads((args.source / "simulated-timeline.json").read_text())
    run(args, timeline["turns"])


if __name__ == "__main__":
    main()
