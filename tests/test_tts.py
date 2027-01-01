import asyncio
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import pytest

from voxstreamkit.backends.moss_nano import MossNano, _segments, _session_options, _ShortEndpoint
from voxstreamkit.tts import speech_service

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from voxstreamkit.server import create_app

PATH = "/v1/audio/speech"
EN = {"text": "Hello", "language": "en"}


class FakeSpeech:
    name = "test"
    sample_rate = 24000
    channels = 1
    voices = {"test": 1}

    def stream(self, text, language, voice=None):
        yield b"\x01\x00"
        yield b"\x02\x00"


@pytest.mark.parametrize("low_memory", [False, True])
def test_moss_session_options_keep_frame_graphs_prepacked(low_memory):
    class Runtime:
        class SessionOptions(dict):
            enable_cpu_mem_arena = True
            add_session_config_entry = dict.__setitem__

    shared = _session_options(Runtime, 2, low_memory=low_memory, prefill=True)
    step = _session_options(Runtime, 2, low_memory=low_memory, prefill=False)
    for options in (shared, step):
        assert options.enable_cpu_mem_arena is not low_memory
        assert options.intra_op_num_threads == 2 and options.inter_op_num_threads == 1
        assert options["session.intra_op.allow_spinning"] == "0"
    assert shared.get("session.disable_prepacking") == ("1" if low_memory else None)
    assert "session.disable_prepacking" not in step


@pytest.mark.parametrize("low_memory", [False, True])
def test_moss_memory_mode_is_passed_to_the_builtin_backend(echo, monkeypatch, low_memory):
    class Nano(FakeSpeech):
        def __init__(self, path, threads, *, low_memory, reference, reference_start):
            assert path == "local-weights" and threads == 2
            assert reference is None and reference_start == 0
            self.low_memory = low_memory

    monkeypatch.setattr("voxstreamkit.backends.moss_nano.MossNano", Nano)
    app = create_app(
        loader=lambda: echo,
        warmup=False,
        tts_model="local-weights",
        tts_threads=2,
        tts_low_memory=low_memory,
    )
    with TestClient(app) as api:
        assert api.get("/health").json()["tts"]["low_memory"] is low_memory
        assert api.post(PATH, json=EN).content == b"\x01\x00\x02\x00"


def test_low_memory_needs_the_builtin_tts_backend():
    with pytest.raises(ValueError, match="--tts-model"):
        create_app(tts_low_memory=True)
    with pytest.raises(ValueError, match="--tts-model"):
        create_app(tts_low_memory=True, tts_model="unused", tts_loader=FakeSpeech)


def test_reference_is_configured_locally_and_cannot_be_replaced_by_a_request(echo, monkeypatch):
    closed = []
    with pytest.raises(ValueError, match="--tts-model"):
        create_app(tts_reference="private.wav")
    with pytest.raises(ValueError, match="--tts-reference"):
        create_app(tts_model="local", tts_reference_start=1)

    class Nano(FakeSpeech):
        voices = {"reference": object(), "Ava": object()}
        default_voice = "reference"

        def __init__(self, path, threads, *, low_memory, reference, reference_start):
            assert reference == "private.wav" and reference_start == 3.5

        def close(self):
            closed.append(True)

    monkeypatch.setattr("voxstreamkit.backends.moss_nano.MossNano", Nano)
    app = create_app(
        loader=lambda: echo,
        warmup=False,
        tts_model="local",
        tts_reference="private.wav",
        tts_reference_start=3.5,
    )
    with TestClient(app) as api:
        health = api.get("/health")
        assert "private.wav" not in health.text
        assert health.json()["tts"]["default_voice"] == "reference"
        for voice in ("reference", "Ava"):
            assert api.post(PATH, json=EN | {"voice": voice}).status_code == 200
        assert api.post(PATH, json=EN | {"voice": "private.wav"}).status_code == 422
    assert closed == [True]


def test_optional_pcm_backend_and_limits(echo):
    seen = []

    class Inspect(FakeSpeech):
        def stream(self, *args):
            seen.append(args)
            yield from super().stream(*args)

    with TestClient(create_app(loader=lambda: echo, tts_loader=Inspect, warmup=False)) as api:
        assert api.get("/health").json()["tts"]["voices"] == ["test"]
        for invalid in [
            {"text": " "},
            {"language": "xx"},
            {"voice": "other"},
            {"text": "x" * 769},
            {"playback_id": ""},
            {"playback_id": "x" * 65},
        ]:
            assert api.post(PATH, json=EN | invalid).status_code == 422
        assert api.post(PATH, json=EN | {"text": "x" * 4096}).status_code == 413
        res = api.post(PATH, json=EN | {"voice": "test", "playback_id": "demo"})
        assert res.status_code == 200
        assert res.headers["X-Sample-Rate"] == "24000"
        assert res.headers["X-Channels"] == "1"
        assert res.headers["X-Audio-Encoding"] == "pcm_s16le"
        assert res.content == b"\x01\x00\x02\x00"
        assert seen == [("Hello", "en", "test")]
        assert api.get("/health").json()["tts"]["active"] == 0
        assert not echo.inputs


def test_speech_slots_are_separate_from_asr(echo):
    started, release = threading.Event(), threading.Event()

    class Slow(FakeSpeech):
        def stream(self, *args):
            started.set()
            assert release.wait(5)
            yield from super().stream(*args)

    app = create_app(loader=lambda: echo, tts_loader=Slow, warmup=False, max_sessions=1)
    with TestClient(app) as api, ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(api.post, PATH, json=EN)
        try:
            assert started.wait(5)
            assert api.get("/health").json()["tts"]["active"] == 1
            assert api.post(PATH, json=EN).status_code == 503
            with api.websocket_connect("/v1/audio/stream") as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_bytes(b"B\x00" * 3200)
                assert ws.receive_json()["type"] == "partial"
                ws.send_json({"type": "finish"})
                assert ws.receive_json()["type"] == "final"
                assert ws.receive_json()["type"] == "done"
        finally:
            release.set()
        assert job.result(timeout=5).status_code == 200
        assert api.post(PATH, json=EN).status_code == 200


def test_step_streaming_and_cancellation_do_not_share_state():
    steps = []
    waiting, release = threading.Event(), threading.Event()

    class Inspect(FakeSpeech):
        def stream(self, text, *args):
            try:
                for i in range(2):
                    steps.append((text, i))
                    if text == "A" and i:
                        waiting.set()
                        assert release.wait(5)
                    yield bytes((ord(text), i))
            finally:
                steps.append((text, "closed"))

    async def run():
        async with speech_service(None, 1, 2, Inspect) as worker:
            a = worker.blocks("A", "en", None)
            b = worker.blocks("B", "ja", None)
            assert await anext(a) == b"A\x00"
            assert await anext(b) == b"B\x00"
            assert steps == [("A", 0), ("B", 0)]
            task = asyncio.create_task(anext(a))
            try:
                assert await asyncio.to_thread(waiting.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
            assert [packet async for packet in b] == [b"B\x01"]
        assert steps.count(("A", "closed")) == steps.count(("B", "closed")) == 1

    asyncio.run(run())


def test_long_segments_respect_token_budget():
    parts = list(_segments("one two three four 五六七八九十。", list, 7))
    assert max(map(len, parts)) <= 7
    assert (
        "".join("".join(part) for part in parts).replace(" ", "") == "onetwothreefour五六七八九十。"
    )


def test_endpoint_bias_needs_both_voiced_duration_and_a_quiet_release():
    import numpy as np

    endpoint = _ShortEndpoint("あなたはどう思いますか", 48000, "ja")
    sound = np.full((3840, 2), 0.1, np.float32)
    quiet = np.zeros_like(sound)
    for _ in range(8):
        endpoint.observe(sound)
    for _ in range(4):
        endpoint.observe(quiet)
    assert endpoint.assistant_draw(0.1) == 0.1
    for _ in range(8):
        endpoint.observe(sound)
    assert endpoint.assistant_draw(0.1) == 0.1
    endpoint.observe(quiet)
    assert endpoint.assistant_draw(0.1) == 0.95
    assert endpoint.assistant_draw(0.98) == 0.98
    endpoint.observe(sound)
    assert endpoint.assistant_draw(0.1) == 0.1


def test_mandarin_endpoint_waits_for_two_quiet_frames_after_enough_speech():
    import numpy as np

    endpoint = _ShortEndpoint("我们出发吧", 48000, "zh")
    sound = np.full((3840, 2), 0.1, np.float32)
    quiet = np.zeros_like(sound)
    for _ in range(6):
        endpoint.observe(sound)
    for _ in range(2):
        endpoint.observe(quiet)
    assert endpoint.assistant_draw(0.2) == 0.2
    endpoint.observe(sound)
    endpoint.observe(quiet)
    assert endpoint.assistant_draw(0.2) == 0.2
    endpoint.observe(quiet)
    assert endpoint.assistant_draw(0.2) == 0.999
    assert endpoint.assistant_draw(0.9999) == 0.9999


def test_short_question_sampling_is_isolated_to_the_japanese_voice():
    from types import SimpleNamespace

    model = MossNano.__new__(MossNano)
    model.empty = {}
    model.sample_rate = 48000
    model.tokenizer = SimpleNamespace(encode=list)
    samples = []

    endpoints = []

    def capture(ids, voice, rng, endpoint):
        samples.append(rng.random())
        endpoints.append(endpoint)
        return iter(())

    model._frames = capture
    for text, language, voice in [
        ("なぜですか？", "ja", None),
        ("本当ですか?", "ja", "Mei"),
        ("本当ですか?", "ja", "Saki"),
        ("Why?", "en", None),
        ("なぜこんなことになったのですか？", "ja", "Mei"),
        ("そうです、いいですか？", "ja", "Mei"),
        ("一二三四五六七八九十百千万億零一二三？", "ja", "Mei"),
    ]:
        list(model.stream(text, language, voice))
    assert samples[0] == samples[1] != samples[2] == samples[3] == samples[4]
    assert endpoints[0] is not endpoints[1]
    assert [bool(e) for e in endpoints] == [True, True, False, False, True, False, False]
    for text, voice in [
        ("我们出发吧。", None),
        ("钥匙在哪儿？", "Junhao"),
        ("钥匙在哪儿？", "Lingyu"),
        ("一二三四五六七八九。", None),
        ("你好，再见。", None),
        ("今天是第3天。", None),
        ("未定稿", None),
    ]:
        list(model.stream(text, "zh", voice))
    assert [bool(e) for e in endpoints[7:]] == [True, True, False, False, False, False, False]
    assert all(draw == samples[2] for draw in samples[7:])


@pytest.mark.skipif(
    "moss" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="requires local MOSS ONNX weights",
)
@pytest.mark.parametrize("low_memory", [False, True])
def test_short_utterances_finish_without_removing_the_internal_pause(monkeypatch, low_memory):
    import numpy as np

    model = MossNano(
        os.getenv("VOXSTREAMKIT_TTS_MODEL", "models"), threads=2, low_memory=low_memory
    )
    for lang, text, minimum in [
        ("ja", "まだ使えますか？", 1.16),
        ("ja", "あなたはどう思いますか？", 1.84),
        ("zh", "我们出发吧。", 0.88),
        ("zh", "钥匙在哪儿？", 0.8),
        ("zh", "几点出发？", 0.8),
    ]:
        audio = list(islice(model.stream(text, lang), 40))
        samples = np.frombuffer(b"".join(audio), "<i2").reshape(-1, model.channels)
        assert minimum <= len(samples) / model.sample_rate <= 2.5
        # Retain every sample up to a natural release. Do not require the
        # unmodified model to run to EOS (it may read on for 30 seconds).
        with monkeypatch.context() as patch:
            patch.setattr(_ShortEndpoint, "assistant_draw", lambda self, draw: draw)
            assert list(islice(model.stream(text, lang), len(audio))) == audio
        assert np.max(np.abs(samples[-model.sample_rate // 20 :].astype(float))) < 170
        if text.startswith("あなた"):
            later = samples[model.sample_rate :].astype(float)
            assert np.max(np.abs(later)) > 2000


def test_playback_priority_prefetches_once_without_blocking_another_listener():
    async def run():
        async with speech_service(None, 1, 3, FakeSpeech) as worker:
            playing = worker.blocks("A", "en", None, "one")
            future = worker.blocks("B", "en", None, "one")
            other = worker.blocks("C", "en", None, "two")
            assert await anext(playing) == await anext(future) == b"\x01\x00"
            pending = asyncio.create_task(anext(future))
            await asyncio.sleep(0)
            assert [b async for b in other] == [b"\x01\x00", b"\x02\x00"]
            assert not pending.done()
            await playing.aclose()
            assert await asyncio.wait_for(pending, 1) == b"\x02\x00"
            await future.aclose()
            assert not worker.playback_locks

    asyncio.run(run())


def test_cancelled_prefetch_does_not_release_current_playback_lock():
    async def run():
        async with speech_service(None, 1, 2, FakeSpeech) as worker:
            playing = worker.blocks("A", "en", None, "same")
            future = worker.blocks("B", "en", None, "same")
            await anext(playing)
            await anext(future)
            pending = asyncio.create_task(anext(future))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert worker.playback_locks["same"].locked()
            assert [b async for b in playing] == [b"\x02\x00"]

    asyncio.run(run())


def test_stream_failure_never_sends_successful_eof(echo):
    import json

    class Truncated(FakeSpeech):
        def stream(self, *args):
            yield b"\x01\x00"
            raise RuntimeError("frame limit")

    async def run():
        events = []
        body = json.dumps(EN).encode()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": PATH,
            "query_string": b"",
            "headers": [
                (b"content-length", str(len(body)).encode()),
                (b"content-type", b"application/json"),
            ],
        }

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(msg):
            events.append(msg)

        app = create_app(loader=lambda: echo, warmup=False, tts_loader=Truncated)
        async with app.router.lifespan_context(app):
            with pytest.raises(RuntimeError, match="frame limit"):
                await app(scope, receive, send)
            assert app.state.speech.active == 0
        assert events[0]["status"] == 200
        assert events[-1]["body"] == b"\x01\x00" and events[-1]["more_body"]

    asyncio.run(run())
