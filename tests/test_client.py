"""Run the WebSocket client without requiring a listening socket or a model."""

import asyncio
import json
import sys
from contextlib import aclosing, asynccontextmanager
from threading import Event
from types import SimpleNamespace

import pytest

pytest.importorskip("websockets.asyncio.client")
from examples.stream_client import microphone, transcribe
from qwen_asr_streamkit.client import stream_pcm


@pytest.fixture
def socket(monkeypatch):
    class Socket:
        def __init__(self):
            self.incoming = asyncio.Queue()
            self.outgoing = asyncio.Queue()
            self.closed = False

        def push(self, kind, **data):
            self.incoming.put_nowait(json.dumps(dict(type=kind, **data)))

        async def recv(self):
            return await self.incoming.get()

        async def send(self, data):
            await self.outgoing.put(data if isinstance(data, str) else bytes(data))

    ws = Socket()

    @asynccontextmanager
    async def connect(url, **options):
        try:
            yield ws
        finally:
            ws.closed = True

    monkeypatch.setattr("qwen_asr_streamkit.client.connect", connect)
    return ws


def test_pcm_live_preview_before_source_ends_and_flush(socket):
    async def run():
        gate = asyncio.Event()

        async def packets():
            yield b""
            yield b"x" * 32001
            await gate.wait()
            yield b"y"

        socket.push("ready")
        async with asyncio.timeout(3), aclosing(stream_pcm(packets())) as events:
            assert (await anext(events))["type"] == "ready"
            preview = asyncio.create_task(anext(events))
            assert await socket.outgoing.get() == b"x" * 32000
            assert await socket.outgoing.get() == b"x"
            socket.push("partial", text="预览")
            assert (await preview)["text"] == "预览"
            assert socket.outgoing.empty()
            gate.set()
            assert await socket.outgoing.get() == b"y"
            assert json.loads(await socket.outgoing.get()) == {"type": "finish"}
            socket.push("final", text="终稿")
            socket.push("done", segments=1)
            assert [e async for e in events] == [
                {"type": "final", "text": "终稿"},
                {"type": "done", "segments": 1},
            ]
        assert socket.closed

    asyncio.run(run())


@pytest.mark.parametrize("server_error", [False, True])
def test_disconnect_or_server_error_cancels_blocked_source(socket, server_error):
    async def run():
        stopped = asyncio.Event()

        async def packets():
            try:
                yield b"pcm!"
                await asyncio.Event().wait()
            finally:
                stopped.set()

        socket.push("ready")
        async with asyncio.timeout(3), aclosing(stream_pcm(packets())) as events:
            await anext(events)
            incoming = asyncio.create_task(anext(events))
            assert await socket.outgoing.get() == b"pcm!"
            if server_error:
                socket.push("error", detail="Idle timeout")
                with pytest.raises(RuntimeError, match="Idle timeout"):
                    await incoming
            else:
                socket.push("partial", text="甲")
                assert (await incoming)["text"] == "甲"
        assert stopped.is_set() and socket.closed
        assert socket.outgoing.empty()

    asyncio.run(run())


def test_source_failure_does_not_wait_for_reply(socket):
    async def packets():
        yield b"pcm!"
        raise ValueError("source failed")

    async def run():
        socket.push("ready")
        async with asyncio.timeout(3), aclosing(stream_pcm(packets())) as events:
            await anext(events)
            with pytest.raises(ValueError, match="source failed"):
                await anext(events)
        assert socket.closed

    asyncio.run(run())


def test_full_server_does_not_read_microphone(socket):
    async def packets():
        pytest.fail("Audio source started before admission")
        yield b""

    async def run():
        socket.push("error", detail="No free ASR session")
        with pytest.raises(RuntimeError, match="No free ASR session"):
            await anext(stream_pcm(packets()))
        assert socket.closed

    asyncio.run(run())


def test_microphone_example_drains_tail_and_prints_only_finals(socket, monkeypatch, capsys):
    stop = Event()

    class Source:
        active = True

        def __init__(self, **options):
            self.callback = options["callback"]

        def __enter__(self):
            for frames in (320, 81):
                data = b"\x01\x01" * frames
                self.callback(data, frames, None, SimpleNamespace(input_overflow=False))
            stop.set()
            return self

        def __exit__(self, *args):
            self.active = False

    fake = SimpleNamespace(RawInputStream=Source, PortAudioError=OSError)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)

    async def run():
        socket.push("ready")
        async with asyncio.timeout(3):
            task = asyncio.create_task(transcribe("ws://test", microphone(stop)))
            assert await socket.outgoing.get() == b"\x01" * 640
            assert await socket.outgoing.get() == b"\x01" * 162
            assert json.loads(await socket.outgoing.get()) == {"type": "finish"}
            socket.push("partial", text="这。", stable_text="", end_ms=20, segment=0)
            socket.push("final", text="这边。", stable_text="这边。", end_ms=25, segment=0)
            socket.push("done")
            await task

    asyncio.run(run())
    output = capsys.readouterr().out
    assert "〔这。〕" in output
    assert output.splitlines()[-1] == "终稿 这边。"
