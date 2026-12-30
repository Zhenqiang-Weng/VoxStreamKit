"""Stream a WAV at playback speed and display live revisions and final segments."""

import argparse
import asyncio
import json
import wave
from time import perf_counter

from websockets.asyncio.client import connect


async def send_audio(ws, source):
    start = perf_counter()
    while packet := source.readframes(320):
        due = start + source.tell() / 16000
        await asyncio.sleep(max(0, due - perf_counter()))
        await ws.send(packet)
    await ws.send(json.dumps({"type": "finish"}))


async def receive_text(ws):
    finals = []
    async for message in ws:
        event = json.loads(message)
        if event["type"] == "done":
            print("终稿", "".join(finals))
            return
        if event["type"] == "error":
            raise RuntimeError(event["detail"])
        if event["type"] == "final":
            finals.append(event["text"])
        stable = event["stable_text"]
        preview = event["text"][len(stable) :]
        print(f"{event['end_ms']:8.1f} ms  {event['segment']}  {stable}〔{preview}〕")
    raise RuntimeError("Stream closed without a done message")


async def transcribe(url, filename):
    with wave.open(filename, "rb") as source:
        if (source.getframerate(), source.getsampwidth(), source.getnchannels()) != (16000, 2, 1):
            raise ValueError("Expected mono 16 kHz PCM16 WAV")
        async with connect(url) as ws:
            ready = json.loads(await ws.recv())
            if ready["type"] != "ready":
                raise RuntimeError(ready)
            async with asyncio.TaskGroup() as group:
                group.create_task(send_audio(ws, source))
                group.create_task(receive_text(ws))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="?", default="examples/fleurs-cmn.wav")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/audio/stream")
    args = parser.parse_args()
    asyncio.run(transcribe(args.url, args.wav))
