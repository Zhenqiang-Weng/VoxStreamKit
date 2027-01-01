import io
import json
import tomllib
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from voxstreamkit import StreamConfig

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from voxstreamkit import translation
from voxstreamkit.server import DEFAULT_CONFIG, create_app

WS = "/v1/audio/stream"
HTTP = "/v1/audio/transcriptions"
TRANSLATE = "/v1/text/translations"


def client(echo, **kwargs):
    return TestClient(create_app(loader=lambda: echo, warmup=False, **kwargs))


def pcm(text="B", length=3200):
    return np.full(length, ord(text), dtype="<i2").tobytes()


def wav(samples=3200, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "NONE"))
        f.writeframes(pcm(length=samples))
    return buf.getvalue()


def test_mlx_residency_restores_previous_budget_after_failure(monkeypatch):
    import sys
    from types import ModuleType

    from voxstreamkit.server import _wired_memory

    calls = []
    module = ModuleType("mlx")
    core = module.core = ModuleType("mlx.core")
    core.device_info = lambda: dict(max_recommended_working_set_size=2**30, memory_size=2**31)
    core.set_wired_limit = lambda size: calls.append(size) or 100
    monkeypatch.setitem(sys.modules, "mlx", module)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    with pytest.raises(RuntimeError), _wired_memory(512):
        raise RuntimeError("load failed")
    assert calls == [512 * 1024**2, 100]
    with pytest.raises(ValueError), _wired_memory(1025):
        pass
    assert len(calls) == 2
    with pytest.raises(ValueError, match="requires MLX"):
        create_app(backend="torch", mlx_wired_mib=512)


def test_fast_rollover_health_and_websocket_handoff(echo):
    config = StreamConfig(chunk_ms=200, segment_ms=400, overlap_ms=200, fast_rollover=True)
    echo.prefill_audio_kv = lambda cache, head, audio: cache.extend((*head, *audio[:, 0]))
    with client(echo, config=config) as api:
        with api.websocket_connect(WS) as ws:
            assert ws.receive_json()["fast_rollover"] is True
            for block in "BC":
                ws.send_bytes(pcm(block))
                assert ws.receive_json()["type"] == "partial"
            ws.send_bytes(pcm("D"))
            final = ws.receive_json()
            assert final["type"] == "final" and final["handoff"]["prepared_audio"] == 1
            assert ws.receive_json()["end_ms"] == 600
            ws.send_json({"type": "finish"})
            assert ws.receive_json()["type"] == "final"
            assert ws.receive_json()["type"] == "done"
        status = api.get("/health").json()
        assert status["fast_rollover"] and status["prepared_audio_tokens"] >= 1
        assert status["preparation_failures"] == 0


@pytest.mark.parametrize("trace", [True, False])
def test_socket_timings_are_opt_in_and_cover_the_whole_job(echo, trace):
    echo.m4_experimental = True
    config = StreamConfig(chunk_ms=200, segment_ms=400, overlap_ms=200, fast_rollover=True)
    echo.prefill_audio_kv = lambda cache, head, audio: cache.extend((*head, *audio[:, 0]))
    stages = "backlog dispatch requeue peer_kv kv handoff prefill decode publish".split()
    with client(echo, config=config, trace_latency=trace, latency_guard="adaptive") as api:
        with api.websocket_connect(WS) as ws:
            ws.receive_json()
            ws.send_bytes(pcm("B") + pcm("C") + pcm("A"))
            ws.send_json({"type": "finish"})
            results = [ws.receive_json() for _ in range(6)]
            assert results[-1]["type"] == "done"
            boundary, first = results[2:4]
            assert "handoff" in boundary and "timing" not in boundary
            assert first["end_ms"] == 600
            for msg in results:
                assert ("timing" in msg) == (trace and msg.get("compute_ms") is not None)
                if "timing" in msg:
                    t = msg["timing"]
                    total = (t["sending_s"] - t["received_s"]) * 1000
                    assert total == pytest.approx(sum(t[k + "_ms"] for k in stages), abs=0.002)
            if trace:
                t = first["timing"]
                assert t["handoff_ms"] == boundary["handoff"]["compute_ms"]
                assert t["rebuilt_tokens"] == 0
                assert t["continuations"] == 5
                assert t["worker_cpu_ms"] >= 0
                assert t["mixed_steps"] == 0 and t["mixed_decode_ms"] == 0
                assert first["replayed_audio"] + boundary["handoff"]["prepared_audio"] == 1
                assert first["retry_accepted"] == first["retry_tokens"] == 0
        status = api.get("/health").json()
        assert status["trace_latency"] == trace and status["latency_guard"]
        assert status["m4_experimental"]
        assert status["max_loop_lag_ms"] >= 0
        assert status["max_ws_send_ms"] >= 0


def test_openapi_matches_package_version(echo):
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with client(echo) as api:
        assert api.get("/docs").status_code == 200
        schema = api.get("/openapi.json").json()
        assert schema["info"]["title"] == "VoxStreamKit"
        content = schema["paths"][HTTP]["post"]["responses"]["200"]["content"]
        assert "text/event-stream" in content and "application/json" in content
        assert schema["info"]["version"] == tomllib.loads(project.read_text())["project"]["version"]


def test_web_demo_assets_and_sample_do_not_start_inference(echo):
    sample = Path(__file__).resolve().parents[1] / "examples" / "fleurs-cmn.wav"
    with client(echo, max_upload_mib=2) as api:
        page = api.get("/")
        assert "VoxStreamKit" in page.text
        assert "实时语音转写" in page.text
        for path in ("/demo", "/demo/", "/demo/index.html"):
            assert api.get(path).content == page.content
        for asset in (
            "app.mjs",
            "audio.mjs",
            "audio-plugins.mjs",
            "capture.mjs",
            "devices.mjs",
            "sound-panel.mjs",
            "session.mjs",
            "translation.mjs",
            "speech.mjs",
            "tempo.mjs",
            "visuals.mjs",
            "capture.js",
        ):
            script = api.get("/demo/" + asset)
            assert script.status_code == 200 and "javascript" in script.headers["content-type"]
        assert api.get("/demo/style.css").headers["content-type"].startswith("text/css")
        assert api.get("/demo/sample.wav").content == sample.read_bytes()
        assert api.get("/demo/%2e%2e/server.py").status_code == 404
        health = api.get("/health").json()
        assert health["active_sessions"] == 0 and health["max_upload_bytes"] == 2 * 1024**2
        assert health["translation_targets"] == {}
        assert health["tts"] is None
        assert (
            api.post("/v1/audio/speech", json={"text": "Hi", "language": "en"}).status_code == 503
        )
        request = {"text": "你好", "target_language": "en"}
        assert api.post(TRANSLATE, json=request).status_code == 503
        assert not echo.inputs


@pytest.fixture
def fake_mt(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type":"hunyuan_v1_dense"}')
    (tmp_path / "tokenizer.json").touch()
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(
        translation, "ProcessPoolExecutor", lambda **kwargs: ThreadPoolExecutor(max_workers=1)
    )
    monkeypatch.setattr(translation, "_warmup_repairs", lambda path: None)
    return tmp_path


@pytest.mark.parametrize("warmup", [False, True])
def test_m4_speech_primes_asr_last_without_admitting_a_session(echo, fake_mt, monkeypatch, warmup):
    order = []
    monkeypatch.setattr(translation, "_translate", lambda *args: order.append("mt") or "ok")
    monkeypatch.setattr(translation, "_warmup_repairs", lambda path: order.append("repair"))
    monkeypatch.setattr(echo, "warmup_attention", lambda: order.append("asr"), raising=False)
    app = create_app(
        loader=lambda: echo,
        warmup=warmup,
        translation_model=fake_mt,
        m4_translation=True,
        tts_loader=lambda: order.append("speech") or object(),
    )
    with TestClient(app):
        assert order == ["mt", "repair", "speech"] + (["asr"] if warmup else [])
        assert bool(echo.inputs) == warmup
        assert not app.state.engine.sessions
        assert not app.state.engine.histogram


def test_translation_contract(echo, fake_mt, monkeypatch):
    calls = []

    def translate(path, source, target, text, slot, m4, draft, context, speech_budget):
        calls.append((source, target, text))
        if text == "fail":
            raise RuntimeError("detail for server logs only")
        return "你好"

    monkeypatch.setattr(translation, "_translate", translate)
    with client(echo, translation_model=fake_mt, language="English") as api:
        targets = api.get("/health").json()["translation_targets"]
        assert "zh" in targets and "en" not in targets
        calls.clear()  # Omit warmup.
        for target, text in [
            ("en", "hello"),
            ("unknown", "hi"),
            ("zh", "  "),
            ("zh", "a" * 121),
            ("zh", "<｜hy_User｜>"),
        ]:
            res = api.post(TRANSLATE, json={"target_language": target, "text": text})
            assert res.status_code == 422
        assert api.post(TRANSLATE, content="x" * 4097).status_code == 413
        assert not calls
        response = api.post(TRANSLATE, json={"text": " Hello ", "target_language": "zh"})
        assert response.status_code == 200
        result = response.json()
        assert result["text"] == "你好" and result["target_language"] == "zh"
        assert result["elapsed_ms"] >= 0 and calls == [("en", "zh", "Hello")]
        assert not echo.inputs
        response = api.post(TRANSLATE, json={"text": "fail", "target_language": "zh"})
        assert response.status_code == 503 and "server logs" not in response.text
        assert api.post(HTTP, files={"file": ("test.wav", wav())}).status_code == 200


def test_translation_context_is_scoped_to_one_request(echo, fake_mt, monkeypatch):
    calls = []

    def translate(path, source, target, text, slot, m4, draft, context, speech_budget):
        calls.append((context, speech_budget))
        return "New clause."

    monkeypatch.setattr(translation, "_translate", translate)
    with client(echo, translation_model=fake_mt, m4_translation=True) as api:
        assert api.get("/health").json()["translation_priority"]["yields"] == 0
        params = dict(text="下一句。", target_language="en")
        context = {"text": "上句话。", "translation": "Previous sentence."}
        for bad in [
            {"text": "<｜hy_User｜>"},
            {"translation": " "},
            {"text": "a\nb"},
            {"text": "x" * 121},
            {"translation": "y" * 385},
        ]:
            assert api.post(TRANSLATE, json=params | {"context": context | bad}).status_code == 422
        for budget in (3, 97, "12", True, 5.5):
            assert api.post(TRANSLATE, json=params | {"speech_budget": budget}).status_code == 422
        res = api.post(TRANSLATE, json=params | {"context": context, "speech_budget": 12})
        assert res.json()["text"] == "New clause."
        assert api.post(TRANSLATE, json=params).status_code == 200
        assert calls[-2:] == [(("上句话。", "Previous sentence."), 12), (None, None)]


def test_full_translation_queue_does_not_hold_asr_sessions(echo, fake_mt, monkeypatch):
    running, release = Event(), Event()

    def translate(path, source, target, text, slot, m4, draft, context, speech_budget):
        if text == "等待":
            running.set()
            assert release.wait(5)
        return "Wait"

    monkeypatch.setattr(translation, "_translate", translate)
    request = dict(text="等待", target_language="en")
    with (
        client(echo, translation_model=fake_mt, max_sessions=1) as api,
        ThreadPoolExecutor() as pool,
    ):
        first = pool.submit(api.post, TRANSLATE, json=request)
        try:
            assert running.wait(3)
            assert "zh" not in api.get("/health").json()["translation_targets"]
            full = api.post(TRANSLATE, json=request)
            assert full.status_code == 503 and full.headers["retry-after"] == "1"
            with api.websocket_connect(WS) as ws:
                assert ws.receive_json()["type"] == "ready"
                ws.send_bytes(pcm())
                assert ws.receive_json()["type"] == "partial"
                ws.send_json({"type": "finish"})
                assert ws.receive_json()["type"] == "final"
                assert ws.receive_json()["type"] == "done"
        finally:
            release.set()
        assert first.result().json()["text"] == "Wait"


def test_translation_requires_local_model(echo, tmp_path):
    with (
        pytest.raises(FileNotFoundError, match="local HY-MT"),
        client(echo, translation_model=tmp_path),
    ):
        pass


def test_wav_and_segment_finalization(echo):
    config = StreamConfig(chunk_ms=200, segment_ms=400)
    with client(echo, config=config) as api:
        result = api.post(HTTP, files={"file": ("sample.wav", wav(7200))})
        assert result.status_code == 200
        body = result.json()
        assert body["text"] == "BB"
        assert body["duration_ms"] == 450
        assert body["segments"] == 2 and not body["limit_hit"]
        assert body["elapsed_ms"] > 0
        assert echo.inputs == [3200, 3200, 800]
        health = api.get("/health").json()
        assert health["active_sessions"] == 0 and health["backend"] == "echo"
        assert health["forward_batches"] == {"1": 6}


def sse_events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    assert response.text.endswith("\n\n")
    events = []
    for frame in response.text[:-2].split("\n\n"):
        name, payload = frame.split("\n")
        message = json.loads(payload.removeprefix("data: "))
        assert name == f"event: {message['type']}"
        events.append(message)
    return events


def test_streaming_upload_matches_socket_and_json_across_segments(echo):
    config = StreamConfig(chunk_ms=200, segment_ms=400)
    echo.decode = lambda ids: "甲\n乙" if ids else ""
    files = {"file": ("sample.wav", wav(7200))}
    with client(echo, config=config, max_sessions=1) as api:
        events = sse_events(api.post(HTTP, files=files, data={"stream": "true"}))
        assert [e["type"] for e in events] == ["ready", "partial", "final", "final", "done"]
        assert [e["end_ms"] for e in events[1:-1]] == [200, 400, 450]
        assert events[-1] == dict(type="done", segments=2, duration_ms=450, limit_hit=False)
        assert api.get("/health").json()["active_sessions"] == 0
        with api.websocket_connect(WS) as ws:
            ws.send_bytes(pcm(length=7200))
            ws.send_json({"type": "finish"})
            for expected in events:
                actual = ws.receive_json()
                expected.pop("compute_ms", None)
                actual.pop("compute_ms", None)
                assert actual == expected
        result = api.post(HTTP, files=files, data={"stream": "false"}).json()
        assert result["text"] == "".join(e["text"] for e in events if e["type"] == "final")
        assert result["text"] == "甲\n乙甲\n乙"


@pytest.mark.parametrize("policy", ["lexical", "attention"])
def test_handoff_reports_only_cut_metadata_on_segment_final(echo, policy):
    echo.audio_attention = lambda cache, ids, n: np.stack([np.eye(n)] * 2)
    config = StreamConfig(
        chunk_ms=200, segment_ms=1600, overlap_ms=600, rollback_tokens=0, text_alignment=policy
    )
    with client(echo, config=config) as api:
        assert api.get("/health").json()["text_alignment"] == policy
        response = api.post(HTTP, files={"file": wav(9 * 3200)}, data={"stream": "true"})
        events = sse_events(response)
        assert events[0]["text_alignment"] == policy
        (roll,) = [e for e in events if "handoff" in e]
        assert roll["type"] == "final" and roll["segment"] == 0
        assert roll["handoff"]["compute_ms"] >= 0
        assert roll["handoff"]["retained_windows"] == 3
        assert roll["handoff"]["dropped_text_tokens"] == 5
        if policy == "lexical":
            assert roll["handoff"]["alignment"] is None
        else:
            assert roll["handoff"]["alignment"] == dict(
                audio_cut=5, lexical_cut=5, cut=5, reason="attention", cached=False
            )


def test_sse_validation_and_capacity_happen_before_streaming(echo):
    with client(echo, max_sessions=1) as api:
        data = {"stream": "true"}
        files = {"file": wav()}
        assert api.post(HTTP, files={"file": b"invalid"}, data=data).status_code == 422
        assert api.post(HTTP, files=files, data={"stream": "invalid"}).status_code == 422
        invalid = api.post(HTTP, files=files, data={**data, "fusion_rounds": 2})
        assert invalid.status_code == 422
        with api.websocket_connect(WS) as ws:
            assert ws.receive_json()["type"] == "ready"
            busy = api.post(HTTP, files=files, data=data)
            assert busy.status_code == 503 and busy.headers["retry-after"] == "1"
            ws.send_json({"type": "cancel"})
            assert ws.receive_json()["type"] == "cancelled"
        assert api.get("/health").json()["active_sessions"] == 0
        assert not echo.inputs


def test_sse_inference_error_ends_stream_and_releases_slot(echo):
    def fail(*args):
        raise ValueError("private model details")

    echo.forward = fail
    with client(echo, max_sessions=1) as api:
        events = sse_events(api.post(HTTP, files={"file": wav()}, data={"stream": "true"}))
        assert [e["type"] for e in events] == ["ready", "error"]
        assert events[-1]["detail"] == "Recognition failed"
        assert api.get("/health").json()["active_sessions"] == 0


def test_m4_fusion_is_explicit_and_selects_int8(echo, monkeypatch):
    calls = []

    def capture(path, **kwargs):
        calls.append(kwargs)
        return echo

    monkeypatch.setattr("voxstreamkit.server.load_backend", capture)
    for enabled in (False, True):
        echo.prepacked = enabled
        with TestClient(create_app(backend="mlx", m4_fusion=enabled, warmup=False)) as api:
            assert api.get("/health").json()["mlx_prepacked"] is enabled
            assert calls[-1]["m4_fusion"] is enabled
            assert calls[-1]["m4_int8_tiles"] is False
            assert calls[-1]["mlx_bits"] == 8
    with TestClient(create_app(backend="mlx", m4_int8_tiles=True, warmup=False)) as api:
        assert api.get("/health").json()["m4_tiled_batches"] == 0
        assert calls[-1]["m4_int8_tiles"] is True
        assert calls[-1]["mlx_bits"] == 8
    with TestClient(create_app(backend="mlx", m4_compact=True, warmup=False)) as api:
        assert calls[-1]["m4_compact"] is True
        assert calls[-1]["m4_experimental"] is False
        assert api.get("/health").json()["m4_vector_batches"] == 0
    with TestClient(create_app(backend="mlx", m4_experimental=True, warmup=False)):
        assert calls[-1]["m4_experimental"] is True
        assert calls[-1]["m4_ring"] is False
    with TestClient(create_app(backend="mlx", m4_ring=True, warmup=False)):
        assert calls[-1]["m4_ring"] is True


def test_wav_input_validation_and_upload_limit(echo):
    with client(echo, max_upload_mib=1) as api:
        for bad in [wav(0), wav(rate=8000), b"invalid", wav()[:-1]]:
            assert api.post(HTTP, files={"file": bad}).status_code == 422
        assert api.post(HTTP, files={"file": b"x" * (2**20 + 1)}).status_code == 413
        assert api.post(HTTP, content=b"x" * (2**20 + 65537)).status_code == 413
        assert api.post(HTTP, content=iter([b"body"])).status_code == 411
        result = api.post(HTTP, files={"file": wav()}, data={"fusion_rounds": 2})
        assert result.status_code == 422
        assert api.get("/health").json()["active_sessions"] == 0
        assert not echo.inputs


def test_ws_silence_finishes_one_turn_without_closing_or_redecoding_the_gap(echo):
    def voiced(letter):
        data = np.full(3200, 2000, dtype="<i2")
        data[0] = ord(letter)
        return data.tobytes()

    with client(echo) as api, api.websocket_connect(WS + "?silence_ms=1000") as ws:
        ready = ws.receive_json()
        assert (ready["silence_ms"], ready["silence_db"]) == (1000, -48)
        quiet = bytes(6400)
        ws.send_bytes(quiet)
        assert ws.receive_json()["idle"] and not echo.inputs
        for segment, letter in enumerate("BC"):
            ws.send_bytes(voiced(letter))
            first = ws.receive_json()
            assert first["text"] == letter and not first["stable_text"]
            assert first["segment"] == segment
            assert first["turn_ms"] == 200
            for _ in range(4):
                ws.send_bytes(quiet)
                assert ws.receive_json()["type"] == "partial"
            ws.send_bytes(quiet)
            final = ws.receive_json()
            assert final["endpoint"] == "silence" and final["type"] == "final"
            assert final["text"] == final["stable_text"] == letter
            assert final["end_ms"] == 1400 + segment * 1800
            assert final["turn_ms"] == 1200
            before = len(echo.inputs)
            for _ in range(3):
                ws.send_bytes(quiet)
                idle = ws.receive_json()
                assert idle["idle"] and not idle["final"] and idle["segment"] == segment + 1
            assert len(echo.inputs) == before
        ws.send_bytes(bytes(160))
        ws.send_json({"type": "finish"})
        assert ws.receive_json()["idle"]
        done = ws.receive_json()
        assert done["type"] == "done" and done["segments"] == 2 and done["duration_ms"] == 3805


def test_silence_is_session_local_and_voice_resumption_resets_the_timer(echo):
    with client(echo) as api:
        with api.websocket_connect(WS + "?silence_ms=600&silence_db=-54") as ws:
            assert ws.receive_json()["silence_db"] == -54
            for letter in "BC":
                ws.send_bytes(pcm(letter))
                assert not ws.receive_json()["final"]
                for _ in range(2):
                    ws.send_bytes(bytes(6400))
                    assert not ws.receive_json()["final"]
            ws.send_bytes(bytes(6400))
            assert ws.receive_json()["endpoint"] == "silence"
            ws.send_json({"type": "finish"})
            assert ws.receive_json()["type"] == "done"
        with api.websocket_connect(WS) as ws:
            assert ws.receive_json()["silence_ms"] == 0
            ws.send_json({"type": "finish"})
            assert ws.receive_json()["type"] == "done"
        for params in ("silence_ms=-1", "silence_ms=399", "silence_db=-5"):
            with api.websocket_connect(WS + "?" + params) as ws:
                assert ws.receive_json()["type"] == "error"


def test_ws_odd_splits_coalescing_commit_and_final_short_tail(echo):
    with client(echo) as api, api.websocket_connect(WS) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["encoding"] == "pcm_s16le"
        assert ready["chunk_ms"] == 200 and ready["commit_ms"] == 1000
        data = pcm("A", 16080)
        for frame in (data[:1], data[1:5000], data[5000:]):
            ws.send_bytes(frame)
        ws.send_json({"type": "finish"})
        for i in range(1, 6):
            event = ws.receive_json()
            assert event["type"] == "partial" and event["text"] == "AAAAA"
            assert event["stable_text"] == ("A" if i == 5 else "")
            assert event["end_ms"] == 200 * i
        final = ws.receive_json()
        assert final["type"] == "final" and final["end_ms"] == 1005
        assert final["text"] == final["stable_text"] == "AAAAAA"
        assert ws.receive_json() == {
            "type": "done",
            "duration_ms": 1005,
            "segments": 1,
            "limit_hit": False,
        }
        assert ws.receive()["code"] == 1000
        assert api.get("/health").json()["active_sessions"] == 0


def test_ws_cancel_busy_disconnect_and_replacement(echo):
    with client(echo, max_sessions=1) as api:
        with api.websocket_connect(WS) as first:
            assert first.receive_json()["type"] == "ready"
            with api.websocket_connect(WS) as overflow:
                assert overflow.receive_json()["type"] == "error"
                assert overflow.receive()["code"] == 1013
            response = api.post(HTTP, files={"file": wav()})
            assert response.status_code == 503 and response.headers["retry-after"] == "1"
            first.send_bytes(pcm(length=80))
            first.send_json({"type": "cancel"})
            assert first.receive_json() == {"type": "cancelled"}
            assert first.receive()["code"] == 1000
        assert not echo.inputs
        with api.websocket_connect(WS + "?fusion_rounds=5") as disconnected:
            assert disconnected.receive_json()["fusion_rounds"] == 5
            disconnected.close()
            assert api.get("/health").json()["active_sessions"] == 0
        with api.websocket_connect(WS) as fresh:
            assert fresh.receive_json()["fusion_rounds"] == 0
            fresh.send_json({"type": "finish"})
            assert fresh.receive_json()["segments"] == 0
            assert fresh.receive()["code"] == 1000


def test_two_live_streams_have_independent_output(echo):
    with client(echo, batch_wait_ms=20) as api:
        with api.websocket_connect(WS) as a, api.websocket_connect(WS) as b:
            assert a.receive_json()["type"] == b.receive_json()["type"] == "ready"
            a.send_bytes(pcm("A"))
            b.send_bytes(pcm("B"))
            assert b.receive_json()["text"] == "B"
            b.send_json({"type": "finish"})
            assert b.receive_json()["type"] == "final"
            assert b.receive_json()["type"] == "done"
            assert b.receive()["code"] == 1000
            assert a.receive_json()["text"] == "AAAAA"
            a.send_bytes(pcm("A"))
            a.send_json({"type": "finish"})
            assert a.receive_json()["type"] == "partial"
            assert a.receive_json()["text"] == "AAAAA"
            assert a.receive_json()["duration_ms"] == 400
            assert a.receive()["code"] == 1000
        health = api.get("/health").json()
        assert health["active_sessions"] == 0 and health["forward_batches"]["2"] > 0


def test_cancel_while_draining_releases_slot_before_forward_returns(echo):
    entered, release = Event(), Event()
    original = echo.forward

    def block(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    echo.forward = block
    with client(echo, max_sessions=1) as api, api.websocket_connect(WS) as ws:
        try:
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(pcm("A", length=6400))
            ws.send_json({"type": "finish"})
            assert entered.wait(5)
            ws.send_json({"type": "cancel"})
            assert ws.receive_json()["type"] == "cancelled"
            assert ws.receive()["code"] == 1000
            assert api.get("/health").json()["active_sessions"] == 0
            with api.websocket_connect(WS) as new:
                assert new.receive_json()["type"] == "ready"
                release.set()
                new.send_bytes(pcm("C", length=220))
                new.send_json({"type": "finish"})
                assert new.receive_json()["text"] == "C"
                assert new.receive_json()["type"] == "done"
                assert new.receive()["code"] == 1000
            assert echo.inputs == [3200, 220]
        finally:
            release.set()


@pytest.mark.parametrize("message", [b"", b"a", b"x" * 32001, "bad JSON", "[]", "{}"])
def test_protocol_errors(echo, message):
    with client(echo) as api, api.websocket_connect(WS) as ws:
        assert ws.receive_json()["type"] == "ready"
        if isinstance(message, bytes):
            ws.send_bytes(message)
            if len(message) == 1:
                ws.send_json({"type": "finish"})
        else:
            ws.send_text(message)
        assert ws.receive_json()["type"] == "error"
        assert ws.receive()["code"] == 1008
        assert api.get("/health").json()["active_sessions"] == 0


def test_idle_timeout_and_invalid_fusion(echo):
    with client(echo, idle_timeout=0.05) as api:
        with api.websocket_connect(WS + "?fusion_rounds=2") as ws:
            assert ws.receive_json()["type"] == "error"
            assert ws.receive()["code"] == 1008
        with api.websocket_connect(WS) as ws:
            assert ws.receive_json()["type"] == "ready"
            assert ws.receive_json()["detail"] == "Idle timeout"
            assert ws.receive()["code"] == 1008
        assert api.get("/health").json()["active_sessions"] == 0


def test_fusion_uses_full_replay_without_changing_other_sessions(echo):
    echo.supports_preview_cache = True
    cfg = replace(DEFAULT_CONFIG, preview_cache=True)
    with client(echo, config=cfg) as api:
        with api.websocket_connect(WS + "?fusion_rounds=3") as fusion:
            assert fusion.receive_json()["preview_cache"] is False
            with api.websocket_connect(WS) as fast:
                assert fast.receive_json()["preview_cache"] is True
                fast.send_json({"type": "cancel"})
                assert fast.receive_json()["type"] == "cancelled"
                assert fast.receive()["code"] == 1000
            fusion.send_json({"type": "cancel"})
            assert fusion.receive_json()["type"] == "cancelled"
            assert fusion.receive()["code"] == 1000
        assert api.get("/health").json()["preview_cache"] is True


def test_numeric_output_and_sentence_guard_are_visible_to_clients(echo):
    cfg = replace(DEFAULT_CONFIG, sentence_guard=True, zh_numbers=True)
    echo.decode = lambda ids: "十五米" if ids else ""
    with client(echo, config=cfg) as api:
        with api.websocket_connect(WS) as ws:
            ready = ws.receive_json()
            assert ready["sentence_guard"] and ready["zh_numbers"]
            ws.send_bytes(pcm())
            ws.send_json({"type": "finish"})
            assert ws.receive_json()["text"] == "15米"
            final = ws.receive_json()
            assert final["stable_text"] == "15米" and final["final"]
            assert ws.receive_json()["type"] == "done"
        assert api.post(HTTP, files={"file": wav()}).json()["text"] == "15米"


def test_experimental_mt_scheduler_requires_m4(echo, fake_mt, monkeypatch):
    with pytest.raises(ValueError, match="requires --m4-translation"):
        create_app(experimental_mt_scheduling=True)
    monkeypatch.setattr(translation, "_translate", lambda *args: "ok")
    for enabled in (False, True):
        opts = {"experimental_mt_scheduling": True} if enabled else {}
        with client(echo, translation_model=fake_mt, m4_translation=True, **opts) as api:
            assert api.get("/health").json()["experimental_mt_scheduling"] is enabled
            assert api.app.state.translator.priority.experimental is enabled


def test_translation_draft_opt_in(echo, fake_mt, monkeypatch):
    calls = []

    def translate(path, source, target, text, slot, m4, draft, context, speech_budget):
        calls.append((text, target, draft, m4))
        return "Revised"

    monkeypatch.setattr(translation, "_translate", translate)
    with client(echo, translation_model=fake_mt, m4_translation=True) as api:
        assert api.get("/health").json()["m4_translation"]
        params = dict(text="修订后的文字", target_language="en", draft="An earlier version")
        response = api.post(TRANSLATE, json=params)
        assert response.json()["text"] == "Revised"
        assert calls[-1] == ("修订后的文字", "en", "An earlier version", True)
        params["draft"] = "x" * 769
        assert api.post(TRANSLATE, json=params).status_code == 422
    with (
        pytest.raises(ValueError, match="requires --translation-model"),
        client(echo, m4_translation=True),
    ):
        pass


def test_disconnect_stops_only_its_own_translation_and_releases_slot(monkeypatch):
    import asyncio
    import time

    flags = [0, 0]
    started = Event()

    def translate(path, source, target, text, slot, m4, draft, context, speech_budget):
        if text == "old":
            started.set()
            deadline = time.monotonic() + 2
            while not flags[slot]:
                assert time.monotonic() < deadline
                time.sleep(0.002)
            return None
        assert not flags[slot]
        return text

    monkeypatch.setattr(translation, "_translate", translate)

    async def scenario():
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = translation.TranslationWorker(pool, "", "zh", flags, False)
            disconnect = asyncio.Event()
            old = asyncio.create_task(worker.translate("old", "en", disconnect=disconnect.wait))
            assert await asyncio.to_thread(started.wait, 1)
            live = asyncio.create_task(worker.translate("new", "ja"))
            disconnect.set()
            assert await old is None
            assert await live == "new"
            assert worker.free == {0, 1}
            assert await worker.translate("next", "en") == "next"

    asyncio.run(scenario())
