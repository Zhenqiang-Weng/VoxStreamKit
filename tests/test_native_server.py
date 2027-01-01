"""Real Metal/WebSocket checks. Opt in with VOX_NATIVE_SERVER=/path/to/vox-serve."""

import asyncio
import json
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlsplit

import pytest

pytest.importorskip("httpx")
pytest.importorskip("websockets.sync.client")
import httpx
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from benchmarks.native_soak import MODEL, health, service
from voxstreamkit.client import stream_pcm

BINARY = os.environ.get("VOX_NATIVE_SERVER")
SAMPLE = Path(__file__).parents[1] / "examples" / "fleurs-cmn.wav"
UPLOAD = "/v1/audio/transcriptions"
pytestmark = pytest.mark.skipif(not BINARY, reason="native service and local M4 required")


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    directory = tmp_path_factory.mktemp("native-service")
    with service(
        directory / "service.log",
        binary=Path(BINARY),
        model=Path(os.getenv("VOXSTREAMKIT_MODEL", str(MODEL))),
        sessions=4,
        extra=("--idle-timeout", "2", "--trace-latency"),
    ) as (url, _):
        fresh = health(url)
        assert fresh["startup_ms"] > 0
        assert fresh["prewarmed_slots"] == 4
        assert fresh["opened_sessions"] == fresh["pool_slots_used"] == 0
        assert fresh["forward_batches"] == fresh["encoder_batches"] == {}
        yield url
        assert health(url)["active_sessions"] == 0


def socket(url, query=""):
    return connect(
        url.replace("http://", "ws://") + "/v1/audio/stream" + query,
        open_timeout=5,
        close_timeout=3,
        compression=None,
    )


def message(ws):
    return json.loads(ws.recv(timeout=10))


def terminal(ws, kind, code):
    event = message(ws)
    assert event["type"] == kind
    with pytest.raises(ConnectionClosed):
        ws.recv(timeout=5)
    assert ws.close_code == code


def audio():
    with wave.open(str(SAMPLE)) as wav:
        return wav.readframes(wav.getnframes())


def test_existing_async_client_and_trace(url):
    async def packets():
        yield audio()[:6400]

    async def run():
        endpoint = url.replace("http://", "ws://") + "/v1/audio/stream"
        return [event async for event in stream_pcm(packets(), url=endpoint)]

    start = perf_counter()
    events = asyncio.run(run())
    assert [e["type"] for e in events] == ["ready", "partial", "final", "done"]
    trace = events[1]["timing"]
    assert start <= trace["received_s"] <= trace["sending_s"] <= perf_counter()
    # First input has no previous lane hint. The system prompt is already cached.
    assert trace["estimated_rows"] == trace["largest_mixed_rows"] == 0
    assert trace["prefill_rows"] == 16
    stages = ["backlog", "dispatch", "prefill", "requeue", "decode", "publish"]
    length = sum(trace[name + "_ms"] for name in stages)
    assert length == pytest.approx((trace["sending_s"] - trace["received_s"]) * 1000, abs=0.01)


def recognize(url, pcm, query=""):
    with socket(url, query) as ws:
        hello = message(ws)
        assert hello["type"] == "ready"
        assert hello["chunk_ms"] == 200 and hello["commit_ms"] == 1000
        # A fragmented message followed by odd-sized messages. Both
        # boundaries may cut a single PCM16 sample in half.
        ws.send([pcm[:1], pcm[1:3]])
        for i in range(3, len(pcm), 31999):
            ws.send(pcm[i : i + 31999])
        ws.send('{"type":"finish"}')
        events = [json.loads(frame) for frame in ws]
        assert ws.close_code == 1000 and events[-1]["type"] == "done"
        assert events[-1]["duration_ms"] == len(pcm) / 32
        text, stable, segment = "", "", 0
        for event in events[:-1]:
            assert event["segment"] == segment
            assert event["stable_text"].startswith(stable)
            stable = event["stable_text"]
            assert event["text"].startswith(stable)
            if event["type"] == "final":
                assert stable == event["text"]
                text += stable
                stable = ""
                segment += 1
        assert events[-1]["segments"] == segment
        return text, events


def test_shared_service_and_upload_protocol(url):
    status = health(url)
    assert status["asr_model_instances"] == 1
    assert status["tts"] is None and not status["translation_targets"]
    raw = SAMPLE.read_bytes()
    expected, events = recognize(url, audio())
    assert "篇章" in expected and len(events) > 50
    steps = [e["timing"] for e in events if e["type"] == "partial"]
    assert len(steps) > 40 and all(
        0 < step["estimated_rows"] == step["prefill_rows"] for step in steps[1:]
    )
    with httpx.Client(base_url=url, timeout=30, trust_env=False) as http:
        assert http.get("/demo").status_code == 200
        assert http.get("/demo/sample.wav").content == raw
        assert http.get("/demo/app.mjs").status_code == 200
        assert http.get("/demo/.env").status_code == 404
        assert (
            http.post("/v1/audio/speech", json={"text": "a", "language": "en"}).status_code == 503
        )
        assert http.post("/v1/text/translations", json={}).status_code == 503
        files = {"file": ("input.wav", raw, "audio/wav")}
        reply = http.post(UPLOAD, files=files)
        assert reply.status_code == 200, reply.text
        assert reply.json()["text"] == expected
        assert reply.json()["segments"] == 1
        assert reply.json()["duration_ms"] == len(audio()) / 32
        sse = http.post(UPLOAD, data={"stream": "true"}, files=files)
        assert sse.headers["content-type"].startswith("text/event-stream")
        blocks = [e.splitlines() for e in sse.text.strip().split("\n\n")]
        data = [json.loads(lines[1].removeprefix("data: ")) for lines in blocks]
        assert [lines[0] for lines in blocks] == ["event: " + e["type"] for e in data]
        assert data[0]["type"] == "ready"
        assert data[-1] == events[-1]
        assert "".join(e["text"] for e in data if e["type"] == "final") == expected
        assert http.post(UPLOAD, files={"file": ("bad.wav", raw[:-13])}).status_code == 422
        rejected = http.post(UPLOAD, data={"fusion_rounds": "2"}, files=files)
        assert rejected.status_code == 422


def test_rollover_and_exact_boundary_finish(url):
    # A complete preview after a confirmation must be finalized exactly once.
    pcm = (audio() * 3)[: 26400 * 32]
    _, events = recognize(url, pcm)
    finals = [e for e in events if e["type"] == "final"]
    assert [e["end_ms"] for e in finals] == [24000, 26400]
    assert finals[0]["handoff"]["retained_windows"] == 2
    assert finals[1]["compute_ms"] is not None
    assert len([e for e in events if e["type"] == "partial"]) == 132


def test_abandoned_json_upload_releases_slot(url):
    # A JSON client can leave after uploading the full request but before
    # the server sends any data. It must not finish the whole file in vain.
    def await_active(expected):
        deadline = perf_counter() + 2
        while perf_counter() < deadline:
            if health(url)["active_sessions"] == expected:
                return
            sleep(0.02)
        pytest.fail(f"expected {expected} active sessions")

    req = httpx.Request("POST", url + UPLOAD, files={"file": ("sample.wav", SAMPLE.read_bytes())})
    http = HTTPConnection(urlsplit(url).netloc, timeout=3)
    try:
        http.request("POST", UPLOAD, req.read(), {"Content-Type": req.headers["content-type"]})
        await_active(1)
    finally:
        http.close()
    await_active(0)


@pytest.mark.parametrize(
    ("query", "payload"),
    [
        ("", [b""]),
        ("", [b"a", '{"type":"finish"}']),
        ("", [b"\0" * 32001]),
        ("", [b"\0" * 65536]),
        ("", [[b"\0" * 32000, b"\0" * 32000]]),
        ("", ["bad JSON"]),
        ("", ['{"type":"finish","unknown":true}']),
        ("?silence_ms=399", []),
        ("?silence_db=-81", []),
        ("?fusion_rounds=1", []),
        ("?follow_voice=true", []),
    ],
)
def test_bad_input(url, query, payload):
    with socket(url, query) as ws:
        if payload:
            assert message(ws)["type"] == "ready"
            for frame in payload:
                ws.send(frame)
        terminal(ws, "error", 1008)


def test_admission_cancel_disconnect_and_idle(url):
    with ExitStack() as stack:
        peers = [stack.enter_context(socket(url)) for _ in range(4)]
        for ws in peers:
            assert message(ws)["type"] == "ready"
        assert health(url)["active_sessions"] == 4
        with socket(url) as overflow:
            terminal(overflow, "error", 1013)
        with httpx.Client(base_url=url, timeout=5, trust_env=False) as http:
            rejected = http.post(UPLOAD, files={"file": ("input.wav", SAMPLE.read_bytes())})
            assert rejected.status_code == 503 and rejected.headers["retry-after"] == "1"
            assert health(url)["active_sessions"] == 4
        peers[0].send(b"\0" * 6400)
        peers[0].send('{"type":"cancel"}')
        raw = [json.loads(msg) for msg in peers[0]]
        assert raw[-1] == {"type": "cancelled"}
        with socket(url) as fresh:
            assert message(fresh)["type"] == "ready"
            fresh.send('{"type":"finish"}')
            terminal(fresh, "done", 1000)
    with socket(url) as idle:
        assert message(idle)["type"] == "ready"
        terminal(idle, "error", 1008)


def test_voice_activity_and_stream_local_fusion(url):
    with socket(url, "?silence_ms=400&silence_db=-40&fusion_rounds=3") as ws:
        ready = message(ws)
        assert not ready["preview_cache"] and ready["fusion_rounds"] == 3
        assert ready["silence_ms"] == 400 and ready["silence_db"] == -40
        ws.send(b"\0" * 6400)
        assert message(ws)["idle"]
        # The attributed example starts with almost two seconds of silence.
        # Select a voiced second, then append exactly 600 ms of silence.
        ws.send(audio()[4 * 32000 : 5 * 32000])
        ws.send(b"\0" * (6400 * 3))
        ws.send('{"type":"finish"}')
        events = [json.loads(msg) for msg in ws]
        endpoints = [e for e in events if e.get("endpoint") == "silence"]
        assert len(endpoints) == 1
        assert endpoints[0]["turn_ms"] == 1400 and endpoints[0]["final"]
        assert events[-2]["idle"]
        assert events[-1]["type"] == "done" and events[-1]["segments"] == 1
    assert health(url)["fusion_rounds"] == 0


def test_concurrent_isolation_and_reuse(url):
    sources = [audio()[2 * 32000 : 5 * 32000 + 2], b"\0" * 32102] * 2
    reference, _ = recognize(url, sources[1])
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda pcm: recognize(url, pcm), sources))
    assert results[0][0] and results[2][0]
    assert results[1][0] == results[3][0] == reference
    status = health(url)
    assert status["pool_reuses"] > 0
    assert status["pool_slots_used"] == 4
    assert status["asr_model_instances"] == 1
    assert status["forward_batches"].get("4", 0) > 0
    assert status["failed_requests"] == 0


def test_generic_mlx_prefill_without_m4_kernels(tmp_path):
    # The changed convolution and scheduler are shared by both Metal paths.
    with service(
        tmp_path / "generic.log",
        binary=Path(BINARY),
        model=Path(os.getenv("VOXSTREAMKIT_MODEL", str(MODEL))),
        m4=False,
        extra=("--trace-latency",),
    ) as (url, _):
        pcm = audio()[2 * 32000 : 5 * 32000 + 2]
        with ThreadPoolExecutor(2) as pool:
            voiced, silent = pool.map(lambda samples: recognize(url, samples), [pcm, bytes(32102)])
        assert voiced[0] and silent[0] == recognize(url, bytes(32102))[0]
        hints = [event["timing"] for event in voiced[1] if event.get("timing")]
        assert any(t["estimated_rows"] for t in hints)
        assert all(t["estimated_rows"] in (0, t["prefill_rows"]) for t in hints)
        status = health(url)
        assert not status["m4_ring"] and not status["failed_requests"]
        assert status["asr_model_instances"] == 1


@pytest.mark.skipif(
    not (os.getenv("VOX_NATIVE_MT") and os.getenv("VOX_NATIVE_TTS")),
    reason="optional translation and MOSS weights required",
)
def test_optional_translation_and_streamed_speech(tmp_path):
    with (
        service(
            tmp_path / "combined.log",
            binary=Path(BINARY),
            model=Path(os.getenv("VOXSTREAMKIT_MODEL", str(MODEL))),
            extra=(
                "--translation-model",
                os.environ["VOX_NATIVE_MT"],
                "--tts-model",
                os.environ["VOX_NATIVE_TTS"],
            ),
        ) as (url, _),
        httpx.Client(base_url=url, timeout=45, trust_env=False) as http,
    ):
        status = health(url)
        assert "en" in status["translation_targets"] and "zh" not in status["translation_targets"]
        assert "Ava" in status["tts"]["voices"]
        target = "/v1/text/translations"
        request = {"text": "明天上午九点开会。", "target_language": "en"}
        reply = http.post(target, json=request)
        assert reply.status_code == 200, reply.text
        text = reply.json()["text"]
        assert "tomorrow" in text.lower()
        assert reply.json()["target_language"] == "en"
        invalid = dict(request, speech_budget=2)
        assert http.post(target, json=invalid).status_code == 422
        request = dict(text=text, language="en", voice="Ava")
        speech = "/v1/audio/speech"
        with http.stream("POST", speech, json=request) as response:
            assert response.status_code == 200
            assert response.headers["x-audio-encoding"] == "pcm_s16le"
            assert response.headers["x-sample-rate"] == "48000"
            chunks = list(response.iter_raw())
            assert len(chunks) > 1 and all(len(chunk) % 2 == 0 for chunk in chunks)
            assert any(any(chunk) for chunk in chunks)
        assert http.post(speech, json=dict(request, voice="missing")).status_code == 422
        assert health(url)["tts"]["active"] == 0
