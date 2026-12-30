"""Send microphone audio or a paced WAV to the ASR server and display live captions."""

import argparse
import asyncio
import signal
from contextlib import aclosing
from pathlib import Path
from threading import Event
from time import perf_counter

from qwen_asr_streamkit.client import DEFAULT_URL, stream_pcm
from qwen_asr_streamkit.inputs import mic_packets, wav_packets
from qwen_asr_streamkit.stream import SAMPLE_RATE


async def playback(filename):
    start = perf_counter()
    samples = 0
    for packet in wav_packets(Path(filename)):
        samples += len(packet)
        await asyncio.sleep(max(0, start + samples / SAMPLE_RATE - perf_counter()))
        yield packet.tobytes()


async def microphone(stop):
    packets = mic_packets(stop)
    # PortAudio's blocking read must not delay receiving server events.
    try:
        while (packet := await asyncio.to_thread(next, packets, None)) is not None:
            yield packet.astype("<i2", copy=False).tobytes()
    finally:
        stop.set()


async def transcribe(url, source):
    finals = []
    async with aclosing(source), aclosing(stream_pcm(source, url=url)) as events:
        async for event in events:
            if event["type"] == "ready":
                continue
            if event["type"] == "done":
                print("终稿", "".join(finals), flush=True)
                return
            if event["type"] == "final":
                finals.append(event["text"])
            stable = event["stable_text"]
            preview = event["text"][len(stable) :]
            line = f"{event['end_ms']:8.1f} ms  {event['segment']}  {stable}〔{preview}〕"
            print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("wav", nargs="?", default="examples/fleurs-cmn.wav")
    source.add_argument("--mic", action="store_true", help="Stream the microphone until Ctrl+C")
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    if args.mic:
        stop = Event()
        previous = signal.signal(signal.SIGINT, lambda *_: stop.set())
        try:
            asyncio.run(transcribe(args.url, microphone(stop)))
        finally:
            stop.set()
            signal.signal(signal.SIGINT, previous)
    else:
        asyncio.run(transcribe(args.url, playback(args.wav)))
