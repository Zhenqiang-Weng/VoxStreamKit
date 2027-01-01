"""One local speech backend. Move each iterator forward one PCM block at a time."""

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Protocol
from weakref import WeakValueDictionary

from .speakers import LiveVoice, VoiceBank


class SpeechBackend(Protocol):
    name: str
    sample_rate: int
    channels: int
    voices: dict

    def stream(
        self, text: str, language: str, voice: str | LiveVoice | None = None
    ) -> Iterator[bytes]:
        """Yield interleaved PCM16LE. Each call owns independent synthesis state."""
        ...


class SpeechWorker:
    def __init__(self, backend: SpeechBackend, pool, capacity, speakers=None):
        self.backend = backend
        self.pool = pool
        self.capacity = capacity
        self.active = 0
        self.playback_locks = WeakValueDictionary()
        self.speakers = speakers

    def info(self):
        info = {
            "backend": self.backend.name,
            "sample_rate": self.backend.sample_rate,
            "channels": self.backend.channels,
            "encoding": "pcm_s16le",
            "voices": list(self.backend.voices),
            "low_memory": bool(getattr(self.backend, "low_memory", False)),
            "active": self.active,
            "capacity": self.capacity,
        }
        if getattr(self.backend, "default_voice", None):
            info["default_voice"] = self.backend.default_voice
        if self.speakers:
            info["follow_voice"] = True
        resident = getattr(self.backend, "resident", None)
        if resident is not None:
            info.update(
                resident=True,
                pinned_bytes=resident.pinned_bytes,
                prefix_hits=resident.hits,
                prefix_misses=resident.misses,
                frame_overlap=bool(self.backend.ahead),
            )
        return info

    async def blocks(self, text, language, voice, playback_id=None):
        # One outstanding PCM request per reader. A backend can overlap an
        # internal prediction, but a stalled HTTP reader won't keep producing PCM.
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
async def speech_service(
    model_dir,
    threads,
    capacity,
    loader=None,
    *,
    low_memory=False,
    reference=None,
    reference_start=0.0,
    speaker_model=None,
):
    if threads < 1:
        raise ValueError("--tts-threads must be positive")
    if model_dir is None and loader is None:
        yield None
        return

    def close(backend):
        if loader is None and hasattr(backend, "close"):
            backend.close()

    def load():
        if loader is not None:
            return loader()
        from .backends.moss_nano import MossNano

        backend = MossNano(
            model_dir,
            threads,
            low_memory=low_memory,
            reference=reference,
            reference_start=reference_start,
        )
        prompts = [("Welcome to the demo.", "en", 16)]
        if reference is None and getattr(backend, "resident", None) is not None:
            prompts.append(("準備はできましたか？", "ja", 1))
        try:
            for text, language, count in prompts:
                packets = backend.stream(text, language)
                try:
                    for _ in range(count):
                        if next(packets, None) is None:
                            break
                finally:
                    packets.close()
        except BaseException:
            close(backend)
            raise
        return backend

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech")
    try:
        backend = await asyncio.get_running_loop().run_in_executor(pool, load)
        bank = None
        try:
            if speaker_model is not None:
                bank = await asyncio.get_running_loop().run_in_executor(
                    pool, VoiceBank, speaker_model, model_dir, capacity
                )
                bank.on_forget = lambda voice: pool.submit(backend.forget_voice, voice)
            yield SpeechWorker(backend, pool, capacity, bank)
        finally:
            if bank:
                await asyncio.to_thread(bank.close)
            await asyncio.get_running_loop().run_in_executor(pool, close, backend)
    finally:
        await asyncio.to_thread(pool.shutdown)
