import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.score_speakers import source_indices
from voxstreamkit.speakers import LiveVoice, SpeakerEncoder, VoiceBank, VoiceStream


def test_speaker_feature_normalization_and_shape():
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(shape=[1, None, 80], name="feats")]

        def get_modelmeta(self):
            return SimpleNamespace(
                custom_metadata_map=dict(
                    sample_rate="16000", feature_normalize_type="global-mean", normalize_samples="1"
                )
            )

        def run(self, outputs, inputs):
            x = inputs["feats"]
            assert x.shape == (1, 98, 80)
            assert x.dtype == np.float32 and np.max(abs(x.mean(axis=1))) < 1e-4
            return [np.array([[3.0, 4.0]], np.float32)]

    embed = SpeakerEncoder(Session())
    np.testing.assert_allclose(embed(np.random.default_rng(4).normal(size=16000)), [0.6, 0.8])


class Bank(VoiceBank):
    def __init__(self):
        self.capacity = 8
        self.prompts = OrderedDict()
        self.draining = OrderedDict()
        self.on_forget = None
        self.pool = ThreadPoolExecutor(1)
        self.encoder = self
        self.calls = 0

    def run(self, outputs, feeds):
        self.calls += 1
        assert feeds["waveform"].shape == (1, 2, 115200)
        return np.zeros((1, 30, 16), np.int32), np.array([30])

    def embed(self, x):
        return np.array([1, 0] if x[0] > 0 else [0, 1])


def test_same_speaker_returns_after_a_pause_without_reencoding_or_cross_stream_access():
    async def run():
        bank = Bank()
        stream = VoiceStream(bank)
        other = VoiceStream(bank)
        tone = np.tile(np.array([500, -500], np.int16), 19200)
        pause = np.zeros(9600, np.int16)

        def event(tracker):
            result = {}
            tracker.annotate(result)
            return result.get("speaker")

        async def turn(tracker, sign):
            tracker.feed(pause)
            assert not event(tracker)
            tracker.feed(sign * tone[:-1])
            pending = event(tracker)
            assert pending["index"] == 0
            assert tracker.pending is None
            tracker.feed(sign * tone[-1:])
            await tracker.pending
            await asyncio.sleep(0)
            choice = event(tracker)
            assert pending["source_start"] == choice["source_start"]
            return choice

        try:
            a = await turn(stream, 1)
            assert a["start_ms"] == 600 and a["index"] == 1
            stream.annotate({"text": "出发😀", "final": True})
            stream.annotate({"text": "走", "final": False})
            b = await turn(stream, -1)
            assert b["index"] == 2 and b["source_start"] == 5
            c = await turn(stream, 1)
            assert c["index"] == 1 and a["voice"] == c["voice"]
            assert bank.calls == 2
            d = await turn(other, 1)
            assert d["index"] == 1 and d["voice"] != a["voice"]
            assert isinstance(bank.prompts[d["voice"]], LiveVoice)
            stream.close()
            assert list(bank.prompts) == [d["voice"]]
            other.close(drain=True)
            assert d["voice"] in bank.prompts
        finally:
            bank.close()
        assert not bank.prompts

    asyncio.run(run())


def test_short_and_quiet_turns_do_not_build_a_voice_profile():
    bank = Bank()
    try:
        stream = VoiceStream(bank)
        stream.feed(np.zeros(51200, np.int16))
        assert not stream.change
        for _ in range(3):
            stream.feed(np.ones(16000, np.int16) * 8192)
            stream.feed(np.zeros(16000, np.int16))
        assert not bank.calls and not stream.pending
        assert stream.change["index"] == 0
    finally:
        bank.close()


def test_offline_speaker_scoring_uses_transcript_boundaries_even_after_an_insert():
    groups = [dict(text="欢迎大家"), dict(text="请入座")]
    final = "欢迎大家。请先入座。"
    spans = [dict(start=0, end=4), dict(start=4, end=10)]
    assert list(source_indices(groups, final, spans)) == [0, 1]


def test_speaker_following_requires_explicit_configuration(echo):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from voxstreamkit.server import create_app

    with pytest.raises(ValueError, match="--tts-model"):
        create_app(tts_speaker_model="embed.onnx")
    with pytest.raises(ValueError, match="--tts-reference"):
        create_app(tts_model="local", tts_speaker_model="embed.onnx", tts_reference="one.wav")
    with TestClient(create_app(loader=lambda: echo, warmup=False)) as client:
        with client.websocket_connect("/v1/audio/stream?follow_voice=1") as ws:
            assert ws.receive_json() == dict(type="error", detail="Speaker following disabled")


def test_completed_streams_expire_without_displacing_active_handles():
    async def run():
        bank = Bank()
        bank.capacity = 1
        dropped = []
        bank.on_forget = dropped.append
        try:
            bank.prompts.update(active="a", old="b", new="c")
            bank.release("old", True)
            timer = bank.draining["old"]
            bank.release("new", True)
            assert timer.cancelled()
            assert list(bank.prompts) == ["active", "new"]
            assert dropped == ["b"]
            bank.release("new", False)
            assert list(bank.prompts) == ["active"]
        finally:
            bank.close()

    asyncio.run(run())


@pytest.mark.parametrize("end", ["finish", "cancel"])
def test_websocket_voice_handle_is_private_and_follows_stream_lifetime(echo, monkeypatch, end):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from voxstreamkit.server import create_app

    bank = Bank()
    forgotten = []

    class Nano:
        name = "fake"
        sample_rate = 48000
        channels = 1
        voices = {"default": 1}

        def __init__(self, *args, **kwargs):
            pass

        def stream(self, text, language, voice=None):
            if voice is not None:
                assert isinstance(voice, LiveVoice)
            yield b"\x01\x00"

        def forget_voice(self, voice):
            forgotten.append(voice)

    monkeypatch.setattr("voxstreamkit.tts.VoiceBank", lambda *args: bank)
    monkeypatch.setattr("voxstreamkit.backends.moss_nano.MossNano", Nano)
    app = create_app(
        loader=lambda: echo, warmup=False, tts_model="local", tts_speaker_model="local.onnx"
    )
    path = "/v1/audio/speech"
    with TestClient(app) as client:
        assert client.get("/health").json()["tts"]["follow_voice"]
        with client.websocket_connect("/v1/audio/stream?follow_voice=1") as ws:
            assert ws.receive_json()["type"] == "ready"
            block = np.tile(np.array([500, -500], dtype="<i2"), 1600).tobytes()
            for _ in range(24):
                ws.send_bytes(block)
                event = ws.receive_json().get("speaker", {})
                if event.get("index"):
                    break
            assert event["index"] == 1
            token = event["voice"]
            assert token not in client.get("/health").text
            body = {"text": "Hello", "language": "en", "voice": token}
            assert client.post(path, json=body).headers["X-Voice-Source"] == "live"
            ws.send_json({"type": end})
            while ws.receive_json()["type"] not in ("done", "cancelled"):
                pass
            assert ws.receive()["code"] == 1000
        assert client.post(path, json=body).status_code == (200 if end == "finish" else 422)
    assert not bank.prompts and not bank.draining
    assert len(forgotten) == int(end == "cancel")


def test_live_quiet_retry_cannot_replace_an_audible_start():
    from voxstreamkit.backends.moss_nano import MossNano

    model = MossNano.__new__(MossNano)
    model.tokenizer = SimpleNamespace(decode=lambda ids: "A single sentence.")
    model.sample_rate = 100
    attempts = []

    def packets(ids, voice, rng, endpoint):
        attempts.append(rng)
        if len(attempts) == 1:
            for _ in range(4):
                endpoint.observe(np.zeros(8))
                yield b"quiet"
            pytest.fail("A completely silent head should be retried before publication")
        for power in [0.02, 0, 0, 0, 0, 0.05]:
            endpoint.observe(np.full(8, power))
            yield b"speech"

    model._packets = packets
    assert list(model._live_packets([], None, np.random.default_rng())) == [b"speech"] * 6
    assert len(attempts) == 2


def test_live_release_never_depends_on_concurrent_codec_frame():
    from voxstreamkit.backends.moss_nano import _LiveEndpoint

    check = _LiveEndpoint("It is ready.", 100)
    for _ in range(10):
        check.observe(np.ones(8))
    for _ in range(6):
        check.observe(np.zeros(8))
    assert check.assistant_draw(0.2, 16) == 0.2
    assert check.assistant_draw(0.2, 17) > 0.99
    check.observe(np.ones(8))
    assert check.assistant_draw(0.2, 18) == 0.2


def test_live_japanese_uses_complete_sentences_and_preserves_every_character():
    from voxstreamkit.backends.moss_nano import MossNano

    model = MossNano.__new__(MossNano)
    model.tokenizer = SimpleNamespace(encode=list)
    voice = LiveVoice(np.zeros((1, 16), dtype=np.int32))
    parts = []

    def packets(ids, v, rng, endpoint):
        assert v is voice
        parts.append("".join(ids))
        yield b"sound"

    model._packets = packets
    original = "一度止まってください。右側をよく確認しましょう！"
    assert list(model.stream(original, "ja", voice)) == [b"sound", b"sound"]
    assert parts == ["一度止まってください。", "右側をよく確認しましょう！"]
    assert "".join(parts) == original
