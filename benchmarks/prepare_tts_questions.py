"""Synthesize the fixed Mandarin question set offline with macOS say."""

import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

RATE = 16_000
SCRIPT = Path(__file__).with_name("tts_questions.txt")


def synthesize(text, path):
    subprocess.run(
        [
            "say",
            "-v",
            "Tingting",
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "-o",
            str(path),
            text,
        ],
        check=True,
    )
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (
            1,
            2,
            RATE,
        ) or not w.getnframes():
            raise ValueError(f"Expected nonempty mono 16 kHz PCM16 in {path}")
        return w.readframes(w.getnframes())


def assemble(groups):
    """Each minute has 250 ms of lead-in and 3 s for the voice to drain."""
    data = bytearray(RATE * 2 * 180)
    manifest = []
    for minute, (topic, target, clips) in enumerate(
        zip(("出行", "工作", "生活"), ("en", "ja", "en"), groups, strict=True)
    ):
        if len(clips) != 8:
            raise ValueError("Expected eight pairs per minute")
        free = RATE * 57 - RATE // 4 - sum(len(b) // 2 for _, b in clips)
        if free < 0:
            raise ValueError("Speech exceeds the allotted time. No clips were truncated.")
        cursor = RATE * 60 * minute + RATE // 4
        for i, (text, pcm) in enumerate(clips):
            start = cursor + round(free * i / 7)
            end = start + len(pcm) // 2
            data[2 * start : 2 * end] = pcm
            manifest.append(
                dict(
                    id=len(manifest) + 1,
                    topic=topic,
                    target=target,
                    start_ms=start / RATE * 1000,
                    end_ms=end / RATE * 1000,
                    text=text,
                )
            )
            cursor += len(pcm) // 2
    return data, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    out = p.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        groups = []
        for i, block in enumerate(SCRIPT.read_text(encoding="utf-8").strip().split("\n\n")):
            # Synthesize statement and question together, without inserting a pause.
            groups.append(
                [
                    (text, synthesize(text, Path(tmp) / f"{i}-{j}.wav"))
                    for j, text in enumerate(block.splitlines())
                ]
            )
    data, manifest = assemble(groups)
    with wave.open(str(out / "source.wav"), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        w.writeframes(data)
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("PCM SHA-256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
