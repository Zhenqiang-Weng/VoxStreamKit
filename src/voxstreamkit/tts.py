"""One local speech backend. Move each iterator forward one PCM block at a time."""

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Protocol
from weakref import WeakValueDictionary


class SpeechBackend(Protocol):
    name: str
    sample_rate: int
    channels: int
    voices: dict

    def stream(self, text: str, language: str, voice: str | None = None) -> Iterator[bytes]:
        """Yield interleaved PCM16LE. Each call owns independent synthesis state."""
        ...


class SpeechWorker:
    def __init__(self, backend: SpeechBackend, pool, capacity):
        self.backend = backend
        self.pool = pool
        self.capacity = capacity
        self.active = 0
        self.playback_locks = WeakValueDictionary()

    def info(self):
        return {
            "backend": self.backend.name,
            "sample_rate": self.backend.sample_rate,
            "channels": self.backend.channels,
            "encoding": "pcm_s16le",
            "voices": list(self.backend.voices),
            "active": self.active,
            "capacity": self.capacity,
        }

    async def blocks(self, text, language, voice, playback_id=None):
        # A slow reader never queues extra forwards. Advancing different iterators
        # on one executor also lets a new sentence start before a long one ends.
        def generate():
            yield from self.backend.stream(text, language, voice)

        packets = generate()
        loop = asyncio.get_running_loop()
        # Prefetch the first packet of a future phrase, then let the current
        # phrase keep the CPU until EOF. Unrelated players still interleave.
        lock = self.playback_locks.setdefault(playback_id, asyncio.Lock()) if playback_id else None
        owns_lock = False
        try:
            if lock is not None and not lock.locked():
                await lock.acquire()
                owns_lock = True
            while (
                packet := await loop.run_in_executor(self.pool, next, packets, None)
            ) is not None:
                yield packet
                if lock is not None and not owns_lock:
                    await lock.acquire()
                    owns_lock = True
        finally:
            if owns_lock:
                lock.release()
            # A cancelled next() may still be in native code. Serialize close behind it.
            self.pool.submit(packets.close)


@asynccontextmanager
async def speech_service(model_dir, threads, capacity, loader=None):
    if threads < 1:
        raise ValueError("--tts-threads must be positive")
    if model_dir is None and loader is None:
        yield None
        return

    def load():
        if loader is not None:
            return loader()
        from .backends.moss_nano import MossNano

        backend = MossNano(model_dir, threads)
        # Exercise all four graphs, including the incremental decode step.
        packets = backend.stream("Welcome to the demo.", "en")
        try:
            for _ in range(16):
                if next(packets, None) is None:
                    break
        finally:
            packets.close()
        return backend

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech")
    try:
        backend = await asyncio.get_running_loop().run_in_executor(pool, load)
        yield SpeechWorker(backend, pool, capacity)
    finally:
        await asyncio.to_thread(pool.shutdown)
