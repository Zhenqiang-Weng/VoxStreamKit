"""Local WAV and bounded live PCM prompts for Nano."""

import math
import wave
from pathlib import Path

import numpy as np


def read_reference(path, start=0.0):
    """Read a bounded excerpt even when the source is an entire recording."""
    if not math.isfinite(start) or start < 0:
        raise ValueError("--tts-reference-start must be a nonnegative time in seconds")
    with wave.open(str(Path(path).expanduser()), "rb") as wav:
        rate, channels = wav.getframerate(), wav.getnchannels()
        if wav.getsampwidth() != 2 or channels not in (1, 2) or not 16000 <= rate <= 48000:
            raise ValueError("Use a mono or stereo PCM16 WAV between 16 and 48 kHz")
        if start > wav.getnframes() / rate - 2:
            raise ValueError("Provide at least two seconds of reference speech")
        offset = round(start * rate)
        wav.setpos(offset)
        count = min(6 * rate, wav.getnframes() - offset)
        pcm = wav.readframes(count)
    if len(pcm) != count * channels * 2:
        raise ValueError("Truncated reference WAV")
    audio = np.frombuffer(pcm, "<i2").reshape(-1, channels).T.astype(np.float32) / 32768
    return codec_input(audio, rate)


def codec_input(audio, rate):
    if np.max(audio.std(axis=1)) < 0.003:
        raise ValueError("Reference speech is too quiet")
    channels, count = audio.shape
    if rate != 48000:
        # The codec always expects 48 kHz. Only upsample and never change tempo.
        times = np.arange(round(count * 48000 / rate)) * (rate / 48000)
        source = np.arange(count)
        audio = np.stack([np.interp(times, source, row) for row in audio])
    if channels == 1:
        audio = np.repeat(audio, 2, axis=0)
    return np.ascontiguousarray(audio[None], dtype=np.float32)


def encode_reference(path, start, codec, load):
    audio = read_reference(path, start)
    encoder = load(codec / "moss_audio_tokenizer_encode.onnx")
    return encode_prompt(encoder, audio)


def encode_prompt(encoder, audio):
    codes, lengths = encoder.run(
        ["audio_codes", "audio_code_lengths"],
        {"waveform": audio, "input_lengths": np.array([audio.shape[2]], np.int32)},
    )
    count = int(lengths.item())
    if (
        codes.ndim != 3
        or codes.shape[0] != 1
        or codes.shape[2] != 16
        or not (0 < count <= min(75, codes.shape[1]))
    ):
        raise ValueError("Invalid reference code dimensions for MOSS Nano")
    codes = codes[0, :count]
    if codes.min() < 0 or codes.max() >= 1024:
        raise ValueError("Invalid reference audio codes")
    # Keep only the valid rows. No WAV, path or encoder session in the live backend.
    return codes.astype(np.int32, copy=True)
