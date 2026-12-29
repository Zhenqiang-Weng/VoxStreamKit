"""Fetch two fixed public speech samples. Keep all media and reference text local."""

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).parent / "data"
MANUSCRIPT = "https://www.mfa.gov.cn/web/ziliao_674904/zyjh_674906/202502/t20250215_11555652.shtml"
SAMPLES = {
    # bvid, cid, seconds to decode, sha256 of the PCM payload in the reported run
    "lecture": (
        "BV1264y1i7R1",
        385255191,
        180,
        "ccaa55a040017d41e4e996fc96b410750c679da6a553aa7296163605143b4ce4",
    ),
    "speech": (
        "BV1LcA3eXE3b",
        28417786733,
        471,
        "8e492ce386b757ec4b34f55ea2557dcb5ee39a97647a3eab7b5c389164b368af",
    ),
}
REFERENCE_SHA = "2d1beb6b3fffd33d5c931d2eb85e08c7b7dc0153a9d881e59b69899b3823d9bb"


def fetch(url, *options):
    # No login, cookies or stored temporary playback URLs.
    proc = subprocess.run(
        ["curl", "-fsSL", "--proto", "=https", "--max-time", "45", *options, url],
        stdout=subprocess.PIPE,
    )
    if proc.returncode:
        raise RuntimeError(f"Public request failed for {urlsplit(url).hostname}")
    return proc.stdout


def manuscript(raw):
    paragraphs = [
        html.unescape(re.sub("<[^>]*>", "", p).strip())
        for p in re.findall(r"<p\b[^>]*>(.*?)</p>", raw, re.S)
    ]
    start = next(i for i, p in enumerate(paragraphs) if p.startswith("尊敬的"))
    end = paragraphs.index("谢谢！", start)
    return "\n".join(paragraphs[start : end + 1])


def sample_audio(bvid, cid):
    url = f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&fnval=16&qn=16"
    info = json.loads(fetch(url, "-e", f"https://www.bilibili.com/video/{bvid}/"))
    if info.get("code") != 0:
        raise RuntimeError(f"No public playback for {bvid}")
    tracks = info["data"]["dash"]["audio"]
    audio = next(t for t in tracks if t["id"] == 30216 and t["mimeType"] == "audio/mp4")
    src = audio["baseUrl"]
    if not (urlsplit(src).hostname or "").endswith(".bilivideo.com"):
        raise ValueError("Unexpected media host")
    return fetch(
        src,
        "--range",
        "0-2600000",
        "--max-filesize",
        "3000000",
        "--referer",
        "https://www.bilibili.com/",
        "-A",
        "qwen-asr-streamkit/0.1.0",
    )


def convert(source, target, seconds):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-t",
            str(seconds),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        check=True,
    )


def verify(path, expected):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16 kHz PCM16")
        pcm = wav.readframes(wav.getnframes())
    if hashlib.sha256(pcm).hexdigest() != expected:
        raise ValueError(f"{path.name}: PCM differs from the run (check source and FFmpeg version)")
    print(path.name, len(pcm) / 32000, "seconds, verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify existing inputs offline")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    for name, (bvid, cid, duration, digest) in SAMPLES.items():
        wav = ROOT / f"{name}.wav"
        if args.check or wav.exists():
            verify(wav, digest)
            continue
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            source = Path(tmp) / f"{name}.m4s"
            target = Path(tmp) / wav.name
            source.write_bytes(sample_audio(bvid, cid))
            convert(source, target, duration)
            verify(target, digest)
            target.rename(wav)
    ref = ROOT / "speech.txt"
    if args.check or ref.exists():
        text = ref.read_text(encoding="utf-8")
    else:
        text = manuscript(fetch(MANUSCRIPT).decode("utf-8"))
    if hashlib.sha256(text.encode()).hexdigest() != REFERENCE_SHA:
        raise ValueError("The published manuscript has changed")
    if not ref.exists():
        ref.write_text(text, encoding="utf-8")
    print("speech.txt verified. The lecture has no verified transcript.")


if __name__ == "__main__":
    main()
