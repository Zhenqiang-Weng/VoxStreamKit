"""Opt-in tests for an actual local checkpoint and a >=2 second speech recording."""

import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from qwen_asr_streamkit import Stream, StreamConfig, load_backend
from qwen_asr_streamkit.decoding import Decoder
from qwen_asr_streamkit.inputs import wav_packets

WAV = os.getenv("QWEN_ASR_STREAMKIT_TEST_WAV")
MODEL = Path(os.getenv("QWEN_ASR_STREAMKIT_MODEL", "models/Qwen3-ASR-0.6B-hf"))
pytestmark = pytest.mark.skipif(
    not WAV, reason="Set QWEN_ASR_STREAMKIT_TEST_WAV for real inference"
)


@pytest.fixture(scope="module")
def recording():
    samples = np.concatenate(list(wav_packets(Path(WAV))))
    assert samples.size >= 32000
    return samples.astype(np.float32) / 32768.0


@pytest.fixture(
    scope="module", params=os.getenv("QWEN_ASR_STREAMKIT_TEST_DEVICES", "auto").split(",")
)
def backend(request):
    if request.param == "mlx":
        return load_backend(MODEL, backend="mlx", mlx_cache_mib=128)
    return load_backend(MODEL, device=request.param)


def test_cached_decoding_matches_full_prefill(backend, recording):
    first, second = recording[:16000], recording[16000:32000]
    decoder = Decoder(backend)
    first_step = decoder.step(first, (), 32, seal=True)
    prefix = first_step.tokens[:1]
    cached = decoder.step(second, prefix, 32, seal=True)
    assert (cached.cached_audio, cached.encoded_audio) == (13, 13)
    assert not cached.limit_hit

    # A full prefill of the same embeddings isolates KV correctness from the
    # noncausal encoder's dependence on where the waveform was split.
    if backend.name.startswith("mlx/"):
        import mlx.core as mx

        cat = mx.concatenate
    else:
        import torch

        cat = torch.cat
    audio = cat([backend.encode_audio(first), backend.encode_audio(second)])
    cache = backend.new_cache()
    ref = []
    token = backend.forward(
        cache, backend.prompt.before_audio, audio, backend.prompt.after_audio + prefix
    )
    while token not in backend.prompt.eos and len(ref) < 32:
        ref.append(token)
        token = backend.forward(cache, (), None, (token,))
    assert cached.tokens == tuple(ref)


def test_end_to_end(backend, recording):
    stream = Stream(backend, StreamConfig())
    events = stream.feed(recording) + stream.finish()
    assert events[-1].final and events[-1].text
    assert events[-1].end_ms == pytest.approx(len(recording) / 16)
    assert not any(e.stats and e.stats.limit_hit for e in events)
    for a, b in zip(events, events[1:], strict=False):
        if a.segment == b.segment:
            assert b.text.startswith(a.stable_text)
    print(backend.name, events[-1].text)
    if expected := os.getenv("QWEN_ASR_STREAMKIT_EXPECTED"):
        assert "".join(e.text for e in events if e.final) == expected


def test_real_preview_and_commit_clocks(backend, recording):
    stream = Stream(
        backend,
        StreamConfig(chunk_ms=500, window_chunks=8, commit_ms=1000, commit_policy="agreement"),
    )
    events = stream.feed(np.tile(recording, 2)[:56000])
    assert len(events) == 7
    stable = ""
    for i, event in enumerate(events):
        assert event.text.startswith(event.stable_text)
        assert event.stable_text.startswith(stable)
        if event.end_ms % 1000:
            assert event.stable_text == stable
        else:
            assert events[i - 1].text.startswith(event.stable_text)
        stable = event.stable_text
    (final,) = stream.finish()
    assert final.final and final.stable_text == final.text == events[-1].text
    assert final.text.startswith(stable)


def test_template_matches_official_processor(backend, recording):
    if find_spec("torch") is None:
        pytest.skip("The reference processor requires torch")
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    request = processor.apply_transcription_request(audio=recording[:16000], language="zh")
    audio_ids = (processor.audio_token_id,) * 13
    expected = backend.prompt.before_audio + audio_ids + backend.prompt.after_audio
    assert tuple(request.input_ids[0].tolist()) == expected


def _numpy(tensor):
    if hasattr(tensor, "detach"):
        return tensor.detach().float().cpu().numpy()
    return np.array(tensor).astype(np.float32)


def test_exact_cache_matches_native_encoder(backend, recording):
    from qwen_asr_streamkit.encoder import EncoderCache

    # Keep peaks fixed across the window, so the first CNN block is reusable.
    samples = np.tile(recording[:16000], 4)
    samples[16000:] *= 0.5
    state = EncoderCache("exact")
    for end in (8000, 16000, 32000, 48000, 53833):
        x = samples[:end]
        state.begin(x, False)
        cached = _numpy(backend.encode_incremental(x, state))
        native = _numpy(backend.encode_audio(x))
        rel = np.linalg.norm(cached - native) / np.linalg.norm(native)
        assert rel < 0.005
    assert state.cnn_hits >= 1


def test_shift_corrects_first_layer_but_not_the_context(backend, recording):
    a = backend.encode_audio(recording[:16000])
    b = backend.encode_audio(recording[16000:32000])
    h, t = backend.prompt.before_audio, backend.prompt.after_audio
    ids = tuple(backend.tokenizer.encode("今天我们来做一个语音识别的测试").ids)
    samples = []
    for audio in (a, backend.join_audio([a, b])):
        cache = backend.new_cache()
        backend.forward(cache, h, audio, t + ids)
        samples.append(backend.snapshot(cache, len(h) + len(t) + audio.shape[0], ids))
    old, new = samples
    key = _numpy(backend.shift_keys(old.layers[0][0], new.start - old.start))
    target = _numpy(new.layers[0][0])
    assert np.linalg.norm(key - target) / np.linalg.norm(target) < 0.005
    np.testing.assert_allclose(
        _numpy(old.layers[0][1]), _numpy(new.layers[0][1]), atol=0.006, rtol=0.006
    )
    assert not np.allclose(_numpy(old.layers[-1][1]), _numpy(new.layers[-1][1]))


def test_block_preview_shift_and_eviction(backend, recording):
    config = StreamConfig(
        chunk_ms=500,
        window_chunks=4,
        segment_ms=6000,
        overlap_ms=2000,
        encoder_cache="block",
        text_kv="shift",
        text_refresh=1,
        rollback_tokens=1,
        profile=True,
    )
    s = Stream(backend, config)
    x = np.tile(recording, 4)[:128000]
    events = s.feed(x) + s.finish()
    stats = [e.stats for e in events if e.stats]
    assert any(e.text for e in events if e.final)
    assert [e.encoded_audio for e in stats[:4]] == [7, 13, 7, 13]
    assert [e.cached_encoder_kv for e in stats[:4]] == [0, 0, 13, 13]
    assert stats[12].replayed_audio == 26 and stats[12].evicted_audio == 52
    assert stats[12].cached_text_kv == 0 and any(e.cached_text_kv > 0 for e in stats)
    assert max(e.cached_audio + e.encoded_audio + e.replayed_audio for e in stats) <= 78


def test_real_top_k_and_final_refinement(backend, recording):
    config = StreamConfig(
        window_chunks=4,
        hotwords=("语音识别", "中文"),
        top_k=5,
        text_kv="shift",
        text_refresh=1,
        rollback_tokens=4,
    )
    stream = Stream(backend, config)
    samples = np.tile(recording, 4)[:144000]
    partials = stream.feed(samples)
    assert any(e.stats.prior_hits for e in partials)
    assert len(stream.tail_probabilities()) <= config.rollback_tokens + 1
    scorer = stream._decoder.scorer
    assert len(scorer.rows) <= config.rollback_tokens + 1
    for row in scorer.rows.values():
        assert len(row) == 5 and 0 < sum(np.exp(c.logp) for c in row) < 1.001
    (final,) = stream.finish()
    assert final.text.startswith(partials[-1].stable_text) and final.revision is not None
    assert stream.finish() == []


def test_real_attention_probe_and_structured_handoff(backend, recording):
    decoder = Decoder(backend)
    decoder.step(recording[:32000], (), 20, seal=True)
    ids = backend.encode_text("测试文本注意力是否能正确追踪当前语音的位置。")
    a = backend.audio_attention(decoder.cache, ids, decoder.cached_audio)
    assert a.shape == (32, min(len(ids), 32), 26)
    assert np.isfinite(a).all() and (a >= 0).all() and a.sum(-1).max() <= 1.001
    assert a.max() > 0.001
    stream = Stream(
        backend,
        StreamConfig(
            eviction="attention",
            segment_ms=6000,
            overlap_ms=2000,
            window_chunks=1,
            rollback_tokens=2,
        ),
    )
    pcm = np.tile(recording, 4)[: 7 * 16000]
    events = stream.feed(pcm) + stream.finish()
    handoffs = [e.handoff for e in events if e.handoff]
    assert len(handoffs) == 1 and handoffs[0].retained_windows in (1, 2)
    assert events[-1].final
    assert (
        sum(e.stats.replayed_audio for e in events if e.stats) == 13 * handoffs[0].retained_windows
    )
