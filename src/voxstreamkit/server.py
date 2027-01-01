"""Optional HTTP file and WebSocket streaming API for one resident ASR model."""

import argparse
import asyncio
import json
import logging
import os
import struct
import wave
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, replace
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
import uvicorn
from fastapi import (
    FastAPI,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import Headers

from . import __version__
from .backends import load_backend, resolve_backend
from .batching import BusyError, DynamicBatcher
from .speakers import LiveVoice, VoiceStream
from .stream import SAMPLE_RATE, StreamConfig
from .translation import LANGUAGES, translation_service
from .tts import speech_service

LOG = logging.getLogger(__name__)
DEFAULT_CONFIG = StreamConfig(
    chunk_ms=200,
    window_chunks=20,
    commit_ms=1000,
    segment_ms=24000,
    overlap_ms=8000,
    draft_tokens=8,
    rollback_tokens=4,
)
MAX_FRAME = SAMPLE_RATE * 2
WEB_DIR = Path(__file__).with_name("web")


def _sample_path():
    # The checkout and installed wheels share the same attributed FLEURS clip.
    package = Path(__file__).resolve().parent
    if package.parent.name == "src":
        example = package.parents[1] / "examples" / "fleurs-cmn.wav"
        if example.is_file():
            return example
    for entry in distribution("voxstreamkit").files or ():
        if entry.as_posix().endswith("share/voxstreamkit/fleurs-cmn.wav"):
            return entry.locate()
    raise HTTPException(404, "Sample unavailable")


class Transcription(BaseModel):
    text: str
    duration_ms: float
    elapsed_ms: float
    segments: int
    limit_hit: bool


class TranslationContext(BaseModel):
    text: str = Field(min_length=1, max_length=120)
    translation: str = Field(min_length=1, max_length=384)


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=120)
    target_language: str
    draft: str = Field(default="", max_length=768)
    context: TranslationContext | None = None
    speech_budget: int | None = Field(default=None, ge=4, le=96, strict=True)


class Translation(BaseModel):
    text: str
    target_language: str
    elapsed_ms: float


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=768)
    language: str = Field(max_length=8)
    voice: str | None = Field(default=None, max_length=64)
    playback_id: str | None = Field(default=None, min_length=1, max_length=64)


class UploadLimit:
    """Inspect headers only. Do not re-wrap the body or mask an interrupted PCM stream."""

    def __init__(self, app, limit):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            size = Headers(scope=scope).get("content-length", "")
            small = scope["path"] in {"/v1/text/translations", "/v1/audio/speech"}
            maximum = 4096 if small else self.limit + 65536
            if not size.isdecimal() or len(size) > 16:
                response = JSONResponse({"detail": "Content-Length required"}, status_code=411)
                return await response(scope, receive, send)
            if int(size) > maximum:
                response = JSONResponse({"detail": "Upload too large"}, status_code=413)
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


class SpeechResponse(StreamingResponse):
    """Hold one speech slot until EOF or client disconnect, even before first yield."""

    def __init__(self, worker, text, language, voice, playback_id):
        self.worker = worker
        super().__init__(
            worker.blocks(text, language, voice, playback_id),
            media_type="application/octet-stream",
            headers={
                "X-Audio-Encoding": "pcm_s16le",
                "X-Sample-Rate": str(worker.backend.sample_rate),
                "X-Channels": str(worker.backend.channels),
                "X-Voice-Source": "live" if isinstance(voice, LiveVoice) else "configured",
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    async def __call__(self, scope, receive, send):
        self.worker.active += 1
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.worker.active -= 1
            await self.body_iterator.aclose()


def _read_audio(file, limit):
    try:
        with wave.open(file, "rb") as f:
            if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (SAMPLE_RATE, 2, 1):
                raise HTTPException(422, "Expected mono 16 kHz PCM16 WAV")
            n = f.getnframes()
            if n * 2 > limit:
                raise HTTPException(413, "Audio too large")
            data = f.readframes(n + 1)
            if not n or len(data) != n * 2:
                raise HTTPException(422, "Empty or truncated WAV")
            return np.frombuffer(data, dtype="<i2")
    except (wave.Error, EOFError, ValueError, RuntimeError, OverflowError, struct.error) as exc:
        raise HTTPException(422, "Invalid PCM WAV") from exc


def _format(config):
    return dict(
        encoding="pcm_s16le",
        sample_rate=SAMPLE_RATE,
        channels=1,
        chunk_ms=config.chunk_ms,
        commit_ms=config.commit_ms or config.chunk_ms,
        silence_ms=config.silence_ms,
        silence_db=config.silence_db,
        rollback_tokens=config.rollback_tokens,
        draft_tokens=config.draft_tokens,
        preview_cache=config.preview_cache,
        fast_rollover=config.fast_rollover,
        fusion_rounds=config.fusion_rounds,
        sentence_guard=config.sentence_guard,
        zh_numbers=config.zh_numbers,
        text_alignment=config.text_alignment,
    )


class _InputError(ValueError):
    pass


async def _receive(ws, queue, chunk_bytes, timeout):
    # Reassemble split samples and arbitrary packet boundaries before crossing
    # the worker thread. A bounded queue propagates backpressure to the socket.
    buffer = bytearray()
    finishing = False
    while True:
        # Keep watching for a disconnect or cancel while queued audio drains.
        async with asyncio.timeout(None if finishing else timeout):
            msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(msg["code"])
        if msg.get("bytes") is not None:
            received = perf_counter()
            if finishing:
                raise _InputError("Audio after finish")
            data = msg["bytes"]
            if not data or len(data) > MAX_FRAME:
                raise _InputError("Send 1 to 32000 bytes of PCM per binary message")
            buffer.extend(data)
            while len(buffer) >= chunk_bytes:
                await queue.put((bytes(buffer[:chunk_bytes]), received))
                del buffer[:chunk_bytes]
            continue
        try:
            control = json.loads(msg["text"])
        except (ValueError, RecursionError) as exc:
            raise _InputError("Expected JSON control message") from exc
        if control == {"type": "cancel"}:
            return "cancel"
        if finishing or control != {"type": "finish"}:
            raise _InputError("Expected finish or cancel")
        if len(buffer) % 2:
            raise _InputError("Incomplete PCM16 sample")
        if buffer:
            await queue.put((bytes(buffer), received))
        await queue.put(None)
        finishing = True


async def _socket_chunks(queue, voices=None):
    while (item := await queue.get()) is not None:
        data, received = item
        pcm = np.frombuffer(data, dtype="<i2")
        if voices:
            voices.feed(pcm)
        yield pcm, received


async def _file_chunks(pcm, config, request=None):
    chunk = config.chunk_ms * SAMPLE_RATE // 1000
    for offset in range(0, len(pcm), chunk):
        # StreamingResponse monitors disconnects itself. Only poll for plain JSON.
        if request is not None and await request.is_disconnected():
            raise HTTPException(499, "Disconnected")
        yield pcm[offset : offset + chunk], None


async def _decode(session, chunks):
    async for pcm, received in chunks:
        for event in await session.feed(pcm, received_at=received):
            yield event
    for event in await session.finish():
        yield event


def _ready(session, language):
    return dict(type="ready", language=language, **_format(session.config))


async def _updates(session, chunks):
    segments = 0
    duration_ms = 0.0
    capped = False
    async for e in _decode(session, chunks):
        segments += int(e.final)
        duration_ms = e.end_ms
        limit_hit = bool(e.stats and e.stats.limit_hit)
        capped |= limit_hit
        message = dict(
            type="final" if e.final else "partial",
            segment=e.segment,
            end_ms=e.end_ms,
            text=e.text,
            stable_text=e.stable_text,
            final=e.final,
            compute_ms=e.stats.compute_ms if e.stats else None,
            limit_hit=limit_hit,
        )
        if e.handoff:
            message["handoff"] = asdict(e.handoff)
        if e.endpoint:
            message["endpoint"] = "silence"
        if e.idle:
            message["idle"] = True
        if e.turn_ms is not None:
            message["turn_ms"] = e.turn_ms
        if e.stats and session.timing:
            message["replayed_audio"] = e.stats.replayed_audio
            message["retry_tokens"] = e.stats.retry_tokens
            message["retry_accepted"] = e.stats.retry_accepted
        yield message
    yield dict(type="done", duration_ms=duration_ms, segments=segments, limit_hit=capped)


async def _send(ws, queue, session, timeout, voices=None):
    handoff_ms = 0.0
    async for message in _updates(session, _socket_chunks(queue, voices)):
        if voices:
            voices.annotate(message)
        async with asyncio.timeout(timeout):
            timing = session.timing
            if timing:
                if "handoff" in message:
                    handoff_ms = message["handoff"]["compute_ms"]
                if message.get("compute_ms") is not None:
                    message["timing"] = timing.payload(handoff_ms, perf_counter())
                    handoff_ms = 0.0
                start = perf_counter()
            await ws.send_json(message)
            if timing:
                session.engine.max_send = max(session.engine.max_send, perf_counter() - start)


def _sse(message):
    data = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    return f"event: {message['type']}\ndata: {data}\n\n"


class _FileStream(StreamingResponse):
    """Own the admission slot until the response ends, even if the first send fails."""

    def __init__(self, session, pcm, language):
        self.session = session
        super().__init__(
            self._events(pcm, language),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    async def _events(self, pcm, language):
        yield _sse(_ready(self.session, language))
        try:
            chunks = _file_chunks(pcm, self.session.config)
            async for message in _updates(self.session, chunks):
                yield _sse(message)
        except Exception:
            # Headers have been sent. Report the failure in-band, without a done event.
            LOG.exception("Streaming file recognition failed")
            yield _sse(dict(type="error", detail="Recognition failed"))

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.session.close()


async def _exchange(ws, session, timeout, voices=None):
    queue = asyncio.Queue(maxsize=8)
    chunk = session.config.chunk_ms * SAMPLE_RATE // 1000
    reader = asyncio.create_task(_receive(ws, queue, 2 * chunk, timeout))
    writer = asyncio.create_task(_send(ws, queue, session, timeout, voices))
    try:
        done, _ = await asyncio.wait((reader, writer), return_when=asyncio.FIRST_COMPLETED)
        if reader in done and reader.result() == "cancel":
            return "cancelled"
        await writer
        return "finished"
    finally:
        reader.cancel()
        writer.cancel()
        await asyncio.gather(reader, writer, return_exceptions=True)


@contextmanager
def _wired_memory(mib):
    """Bound process-local MLX residency for the lifetime of this service."""
    if not mib:
        yield
        return
    import mlx.core as mx

    size = mib * 1024**2
    info = mx.device_info()
    if not 0 < size <= info["max_recommended_working_set_size"] or size >= info["memory_size"]:
        raise ValueError("Requested MLX wired memory exceeds the device limit")
    previous = mx.set_wired_limit(size)
    try:
        yield
    finally:
        mx.set_wired_limit(previous)


def create_app(
    *,
    model_dir=None,
    translation_model=None,
    m4_translation=False,
    experimental_mt_scheduling=False,
    tts_model=None,
    tts_threads=1,
    tts_low_memory=False,
    tts_reference=None,
    tts_reference_start=0.0,
    tts_speaker_model=None,
    tts_loader=None,
    backend="auto",
    device="auto",
    language="zh",
    mlx_bits=None,
    m4_fusion=False,
    m4_int8_tiles=False,
    m4_compact=False,
    m4_experimental=False,
    m4_ring=False,
    config=DEFAULT_CONFIG,
    max_batch_size=4,
    max_sessions=8,
    batch_wait_ms=3.0,
    trace_latency=False,
    latency_guard=None,
    mlx_wired_mib=0,
    idle_timeout=30.0,
    max_upload_mib=32,
    warmup=True,
    loader=None,
):
    """ASGI factory. The ASR worker and optional translation process own separate models."""
    if experimental_mt_scheduling and not m4_translation:
        raise ValueError("--experimental-mt-scheduling requires --m4-translation")
    if tts_low_memory and (tts_model is None or tts_loader is not None):
        raise ValueError("--tts-low-memory requires the built-in --tts-model backend")
    if tts_reference is not None and (tts_model is None or tts_loader is not None):
        raise ValueError("--tts-reference requires the built-in --tts-model backend")
    if tts_reference_start and tts_reference is None:
        raise ValueError("--tts-reference-start requires --tts-reference")
    if tts_speaker_model is not None:
        if tts_model is None or tts_loader is not None:
            raise ValueError("--tts-speaker-model requires the built-in --tts-model backend")
        if tts_reference is not None:
            raise ValueError("Choose either --tts-speaker-model or --tts-reference")
    if idle_timeout <= 0 or max_upload_mib <= 0:
        raise ValueError("Timeout and upload limit must be positive")
    limit = max_upload_mib * 1024**2
    if mlx_wired_mib and (mlx_wired_mib < 0 or resolve_backend(backend, device) != "mlx"):
        raise ValueError("--mlx-wired-mib requires MLX and a nonnegative limit")

    def load():
        runtime = resolve_backend(backend, device)
        bits = 8 if runtime == "mlx" and mlx_bits is None else mlx_bits
        path = model_dir or os.getenv("VOXSTREAMKIT_MODEL") or "models/Qwen3-ASR-0.6B-hf"
        return load_backend(
            path,
            backend=runtime,
            device=device,
            language=language,
            mlx_bits=bits,
            m4_fusion=m4_fusion,
            m4_int8_tiles=m4_int8_tiles,
            m4_compact=m4_compact,
            m4_experimental=m4_experimental,
            m4_ring=m4_ring,
            mlx_cache_mib=128,
        )

    @asynccontextmanager
    async def lifespan(app):
        # Loading the translation and codec weights can leave the first ASR
        # chunk cold. Warm the live path last, before accepting any audio.
        defer_warmup = (
            warmup and m4_translation and (tts_model is not None or tts_loader is not None)
        )
        with _wired_memory(mlx_wired_mib):
            async with (
                DynamicBatcher(
                    loader or load,
                    config,
                    max_batch_size=max_batch_size,
                    max_sessions=max_sessions,
                    wait_ms=batch_wait_ms,
                    warmup=warmup and not defer_warmup,
                    trace_latency=trace_latency,
                    latency_guard=latency_guard,
                ) as engine,
                translation_service(
                    translation_model,
                    language,
                    max_sessions,
                    m4=m4_translation,
                    engine=engine,
                    experimental_scheduling=experimental_mt_scheduling,
                ) as translator,
                speech_service(
                    tts_model,
                    tts_threads,
                    max_sessions,
                    tts_loader,
                    low_memory=tts_low_memory,
                    reference=tts_reference,
                    reference_start=tts_reference_start,
                    speaker_model=tts_speaker_model,
                ) as speech,
            ):
                if defer_warmup:
                    await engine.prime()
                app.state.engine = engine
                app.state.translator = translator
                app.state.speech = speech
                yield

    app = FastAPI(
        title="VoxStreamKit",
        version=__version__,
        lifespan=lifespan,
        description=(
            "Upload mono 16 kHz PCM16 WAV (stream=true for SSE) or use WebSocket /v1/audio/stream. "
            "Send binary PCM16LE and then a JSON finish message."
        ),
    )

    app.add_middleware(UploadLimit, limit=limit)

    @app.get("/demo", include_in_schema=False)
    @app.get("/", include_in_schema=False)
    async def demo():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/demo/", include_in_schema=False)
    @app.get("/demo/index.html", include_in_schema=False)
    async def demo_alias():
        return RedirectResponse("../")

    @app.get("/demo/sample.wav", include_in_schema=False)
    def sample():
        return FileResponse(_sample_path(), media_type="audio/wav")

    app.mount("/demo", StaticFiles(directory=WEB_DIR), name="web")

    @app.get("/health")
    async def health():
        engine = app.state.engine
        translator = app.state.translator
        if engine.task.done():
            raise HTTPException(503, "Scheduler stopped")
        return dict(
            status="ok",
            backend=engine.name,
            max_upload_bytes=limit,
            mlx_prepacked=bool(getattr(engine.model, "prepacked", False)),
            mlx_wired_mib=mlx_wired_mib,
            m4_tiled_batches=getattr(getattr(engine.model, "fusion", None), "tiled_batches", 0),
            m4_vector_batches=getattr(getattr(engine.model, "fusion", None), "vector_batches", 0),
            m4_ring_tiled=getattr(engine.model, "ring_tiled", 0),
            m4_ring_wrapped=getattr(engine.model, "ring_wrapped", 0),
            m4_ring_grows=getattr(engine.model, "ring_grows", 0),
            language=language,
            translation_targets=translator.targets if translator else {},
            m4_translation=bool(translator and translator.m4),
            experimental_mt_scheduling=experimental_mt_scheduling,
            tts=app.state.speech.info() if app.state.speech else None,
            translation_priority=translator.priority.metrics()
            if translator and translator.priority
            else None,
            **_format(config),
            **engine.metrics(),
        )

    @app.post("/v1/audio/speech", response_class=StreamingResponse)
    async def synthesize(request: SpeechRequest):
        """Stream one committed sentence as interleaved, headerless PCM16LE."""
        speech = app.state.speech
        if speech is None:
            raise HTTPException(503, "Speech synthesis disabled")
        text = request.text.strip()
        if not text or request.language not in LANGUAGES:
            raise HTTPException(422, "Expected non-empty text and a supported language")
        voice = request.voice
        if voice is not None and voice not in speech.backend.voices:
            voice = speech.speakers.prompts.get(voice) if speech.speakers else None
            if voice is None:
                raise HTTPException(422, "Unknown voice")
        if speech.active >= speech.capacity:
            raise HTTPException(503, "Speech queue full", headers={"Retry-After": "1"})
        return SpeechResponse(speech, text, request.language, voice, request.playback_id)

    @app.post("/v1/text/translations")
    async def translate(request: TranslationRequest, http: Request) -> Translation:
        """Translate one confirmed span. Available targets are advertised by /health."""
        translator = app.state.translator
        if translator is None:
            raise HTTPException(503, "Translation disabled")
        target = request.target_language
        if target not in translator.targets:
            raise HTTPException(422, "Unsupported target language")
        text = request.text.strip()
        if not text or "<｜" in text:
            raise HTTPException(422, "Expected plain text")

        context = None
        if request.context:
            context = (request.context.text.strip(), request.context.translation.strip())
            if any(not s or "<｜" in s or len(s.splitlines()) != 1 for s in context):
                raise HTTPException(422, "Expected a single plain-text context pair")

        async def disconnect():
            # The request body has already been parsed. Stop the old decode when
            # a browser aborts its fetch during a language change or reset.
            while (await http.receive())["type"] != "http.disconnect":
                pass

        start = perf_counter()
        try:
            result = await translator.translate(
                text,
                target,
                request.draft,
                disconnect,
                context=context,
                speech_budget=request.speech_budget,
            )
        except BusyError as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": "1"}) from exc
        except Exception as exc:
            LOG.exception("Translation failed")
            raise HTTPException(503, "Translation failed") from exc
        if result is None:
            raise HTTPException(499, "Translation cancelled")
        return Translation(
            text=result,
            target_language=target,
            elapsed_ms=round((perf_counter() - start) * 1000, 2),
        )

    @app.post(
        "/v1/audio/transcriptions",
        response_model=Transcription,
        responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
    )
    async def transcribe(
        request: Request,
        file: UploadFile,
        fusion_rounds: Annotated[int | None, Form(description="0, 3, 4 or 5")] = None,
        stream: Annotated[bool, Form(description="Stream recognition events as SSE")] = False,
    ) -> Transcription | StreamingResponse:
        """Return JSON, or ready, partial, final and done events after upload with stream=true."""
        if file.size is not None and file.size > limit:
            raise HTTPException(413, "Audio too large")
        try:
            session = app.state.engine.open(fusion_rounds)
        except BusyError as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": "1"}) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        response = None
        try:
            pcm = await asyncio.to_thread(_read_audio, file.file, limit)
            if stream:
                response = _FileStream(session, pcm, language)
                return response
            start = perf_counter()
            texts = []
            capped = False
            async for e in _decode(session, _file_chunks(pcm, session.config, request)):
                capped |= bool(e.stats and e.stats.limit_hit)
                if e.final:
                    texts.append(e.text)
            return Transcription(
                text="".join(texts),
                duration_ms=len(pcm) * 1000 / SAMPLE_RATE,
                elapsed_ms=round((perf_counter() - start) * 1000, 2),
                segments=len(texts),
                limit_hit=capped,
            )
        finally:
            if response is None:
                session.close()

    @app.websocket("/v1/audio/stream")
    async def stream(
        ws: WebSocket,
        fusion_rounds: int | None = None,
        follow_voice: bool = False,
        silence_ms: int | None = None,
        silence_db: int | None = None,
    ):
        await ws.accept()
        session = None
        voices = None
        drain = False
        code = 1000
        message = None
        try:
            try:
                session = app.state.engine.open(
                    fusion_rounds, silence_ms=silence_ms, silence_db=silence_db
                )
            except ValueError as exc:
                raise _InputError(str(exc)) from exc
            if follow_voice:
                speech = app.state.speech
                if speech is None or speech.speakers is None:
                    raise _InputError("Speaker following disabled")
                voices = VoiceStream(speech.speakers)
            await ws.send_json(_ready(session, language))
            if await _exchange(ws, session, idle_timeout, voices) == "cancelled":
                message = {"type": "cancelled"}
            else:
                drain = True
        except WebSocketDisconnect:
            return
        except BusyError as exc:
            code, message = 1013, dict(type="error", detail=str(exc))
        except (_InputError, TimeoutError) as exc:
            code, message = 1008, dict(type="error", detail=str(exc) or "Idle timeout")
        except Exception:
            LOG.exception("WebSocket recognition failed")
            code, message = 1011, dict(type="error", detail="Recognition failed")
        finally:
            if voices:
                voices.close(drain)
            if session is not None:
                session.close()
        try:
            async with asyncio.timeout(idle_timeout):
                if message:
                    await ws.send_json(message)
                await ws.close(code)
        except (WebSocketDisconnect, TimeoutError):
            pass

    return app


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="voxstreamkit serve",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host", default="127.0.0.1", help="Listen address")
    p.add_argument("--port", type=int, default=8000, help="HTTP and WebSocket port")
    p.add_argument(
        "--model",
        dest="model_dir",
        default=argparse.SUPPRESS,
        help="Local model directory, overrides VOXSTREAMKIT_MODEL",
    )
    p.add_argument("--backend", choices=("auto", "mlx", "torch"), default="auto")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--language", default="zh", help="Recognition language for all requests")
    p.add_argument("--tts-model", help="Parent directory of the two MOSS-TTS-Nano ONNX folders")
    p.add_argument("--tts-threads", type=int, default=1, help="CPU threads per TTS operation")
    p.add_argument(
        "--tts-speaker-model",
        metavar="ONNX",
        help="Enable opt-in live speaker following on WebSocket streams",
    )
    p.add_argument(
        "--tts-reference",
        metavar="WAV",
        help="Use one authorized local speaker as the server-wide default (2–6 s of PCM16 WAV)",
    )
    p.add_argument(
        "--tts-reference-start",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Start of the single-speaker excerpt in --tts-reference",
    )
    p.add_argument(
        "--tts-low-memory",
        action="store_true",
        help="Reduce MOSS ONNX memory use at the cost of potentially slower first packets",
    )
    p.add_argument(
        "--translation-model",
        help="Optional local HY-MT1.5-1.8B MLX directory for live text translation",
    )
    p.add_argument(
        "--m4-translation",
        action="store_true",
        help="Fuse INT4 translation projections and verify draft tokens on Apple M4",
    )
    p.add_argument(
        "--experimental-mt-scheduling",
        action="store_true",
        help="Try wider ASR arrival margins and alternate speech forecasts with --m4-translation",
    )
    p.add_argument(
        "--mlx-bits",
        type=int,
        choices=(4, 8),
        default=argparse.SUPPRESS,
        help="MLX decoder bits (default: 8 on MLX)",
    )
    p.add_argument(
        "--m4-fusion", action="store_true", help="Fuse Qwen3-ASR-0.6B MLX INT8 operations on M4"
    )
    p.add_argument(
        "--m4-int8-tiles",
        action="store_true",
        help="Use interleaved INT8 Metal decoder projections on M4 (implies --m4-fusion)",
    )
    p.add_argument(
        "--m4-compact",
        action="store_true",
        help="Share M4 INT8 tiles across prefill and token decoding",
    )
    p.add_argument(
        "--m4-ring",
        action="store_true",
        help="M4 circular KV, blocked attention and adaptive prefill scheduling (implies compact)",
    )
    p.add_argument(
        "--m4-experimental",
        action="store_true",
        help=(
            "Try M4 KV slot reuse and greedy draft retries (implies --m4-compact), "
            "with new scheduling under --latency-guard adaptive"
        ),
    )
    p.add_argument(
        "--sentence-guard",
        action="store_true",
        help="Delay up to two tokens after sentence boundaries",
    )
    p.add_argument(
        "--zh-numbers", action="store_true", help="Render Chinese dates and quantities with digits"
    )
    p.add_argument("--max-batch-size", type=int, default=4, help="Streams per LM forward pass")
    p.add_argument("--max-sessions", type=int, default=8, help="Live sessions, including idle ones")
    p.add_argument("--batch-wait-ms", type=float, default=3.0, help="New-chunk coalescing delay")
    p.add_argument("--trace-latency", action="store_true", help="Emit WebSocket round timings")
    p.add_argument(
        "--latency-guard",
        nargs="?",
        const="adaptive",
        choices=("adaptive", "strict"),
        help="Defer KV work near input deadlines, reserving the last idle slot in adaptive mode",
    )
    p.add_argument(
        "--mlx-wired-mib", type=int, default=0, help="MLX resident memory budget (MiB, macOS 15+)"
    )
    p.add_argument(
        "--idle-timeout", type=float, default=30, help="WebSocket I/O timeout in seconds"
    )
    p.add_argument("--max-upload-mib", type=int, default=32, help="Maximum WAV size in MiB")
    p.add_argument(
        "--fusion-rounds", type=int, choices=(0, 3, 4, 5), default=0, help="Candidate history"
    )
    p.add_argument(
        "--preview-cache",
        action="store_true",
        help="MLX only, reuse KV on previews and replay full context on confirmation",
    )
    p.add_argument(
        "--fast-rollover",
        action="store_true",
        help="Prebuild overlap KV on idle MLX steps and verify drafts across windows",
    )
    p.add_argument(
        "--text-alignment",
        choices=["lexical", "attention"],
        default="lexical",
        help="Choose the stable text boundary at audio rollover",
    )
    args = vars(p.parse_args(argv))
    host, port = args.pop("host"), args.pop("port")
    cfg = replace(
        DEFAULT_CONFIG,
        fusion_rounds=args.pop("fusion_rounds"),
        preview_cache=args.pop("preview_cache"),
        fast_rollover=args.pop("fast_rollover"),
        text_alignment=args.pop("text_alignment"),
        sentence_guard=args.pop("sentence_guard"),
        zh_numbers=args.pop("zh_numbers"),
    )
    app = create_app(config=cfg, **args)
    uvicorn.run(
        app,
        host=host,
        port=port,
        workers=1,
        ws_max_size=MAX_FRAME,
        ws_max_queue=16,
        ws_per_message_deflate=False,
    )
