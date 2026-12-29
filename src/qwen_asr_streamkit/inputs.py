"""Audio sources. The recognizer receives the same 20 ms PCM packets for each."""

import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event
from typing import BinaryIO

import numpy as np

from .stream import SAMPLE_RATE

PACKET = SAMPLE_RATE // 50


def wav_packets(path: Path) -> Iterator[np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("Expected a mono 16 kHz 16-bit PCM WAV file")
        while data := wav.readframes(PACKET):
            yield np.frombuffer(data, dtype="<i2")


def pcm_packets(pipe: BinaryIO) -> Iterator[np.ndarray]:
    pending = b""
    while data := pipe.read(PACKET * 2):
        data = pending + data
        end = len(data) - len(data) % 2
        if end:
            yield np.frombuffer(data[:end], dtype="<i2")
        pending = data[end:]
    if pending:
        raise ValueError("Input ended partway through a PCM16 sample")


def mic_packets(stop: Event) -> Iterator[np.ndarray]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Microphone input requires qwen-asr-streamkit[mic]") from exc

    # PortAudio collects samples independently while the model runs. Bound the
    # backlog and report overflows instead of silently dropping speech.
    packets: Queue[bytes] = Queue(maxsize=250)
    overrun = Event()

    def collect(data, frames, time_info, status):
        if status.input_overflow:
            overrun.set()
        try:
            packets.put_nowait(bytes(data))
        except Full:
            overrun.set()

    try:
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=PACKET, callback=collect
        ) as source:
            print("Listening. Press Ctrl+C to finish.", file=sys.stderr)
            while source.active and not stop.is_set():
                if overrun.is_set():
                    raise RuntimeError("Microphone input overflow. Increase --chunk-ms.")
                try:
                    packet = packets.get(timeout=0.2)
                except Empty:
                    continue
                yield np.frombuffer(packet, dtype=np.int16)
        # When interrupted during inference, finish the in-flight step before
        # stopping capture and transcribing any already acquired packets.
        while not packets.empty():
            yield np.frombuffer(packets.get_nowait(), dtype=np.int16)
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Microphone unavailable: {exc}") from exc
