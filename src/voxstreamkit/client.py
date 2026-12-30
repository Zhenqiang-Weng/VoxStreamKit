"""Async client for the live PCM WebSocket API. No model is loaded on the client."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterable

from websockets.asyncio.client import connect

from .stream import SAMPLE_RATE

DEFAULT_URL = "ws://127.0.0.1:8000/v1/audio/stream"


async def _send_audio(ws, packets):
    max_bytes = SAMPLE_RATE * 2
    async for packet in packets:
        if not isinstance(packet, (bytes, bytearray, memoryview)):
            raise TypeError("Expected PCM16LE bytes")
        data = memoryview(packet).cast("B")
        for start in range(0, len(data), max_bytes):
            await ws.send(data[start : start + max_bytes])
    await ws.send(json.dumps({"type": "finish"}))


def _event(raw):
    event = json.loads(raw)
    if event["type"] == "error":
        raise RuntimeError(event["detail"])
    return event


async def stream_pcm(
    packets: AsyncIterable[bytes], *, url: str = DEFAULT_URL
) -> AsyncGenerator[dict, None]:
    """Send live mono 16 kHz PCM16LE and yield ready, partial, final and done events.

    End the source to flush the last segment. Use contextlib.aclosing if stopping
    iteration early so the server can release the session immediately.
    """
    async with connect(url, compression=None) as ws:
        ready = _event(await ws.recv())
        if ready["type"] != "ready":
            raise RuntimeError("Expected an ASR ready event")
        yield ready
        sender = asyncio.create_task(_send_audio(ws, packets))
        receiver = None
        try:
            while True:
                # A microphone can block indefinitely, and a source can fail while
                # the server is waiting for audio. Observe both directions at once.
                receiver = asyncio.create_task(ws.recv())
                if not sender.done():
                    await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                if sender.done():
                    sender.result()
                event = _event(await receiver)
                if event["type"] not in ("partial", "final", "done"):
                    raise RuntimeError(f"Unexpected ASR event {event['type']!r}")
                yield event
                if event["type"] == "done":
                    return
        finally:
            pending = [task for task in (sender, receiver) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
