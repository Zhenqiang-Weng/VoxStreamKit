"""Opt-in tests for an actual local checkpoint and a >=2 second speech recording."""

import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from qwen_asr_streamkit import Stream, StreamConfig, load_backend
from qwen_asr_streamkit.beam import LocalReview
from qwen_asr_streamkit.decoding import Decoder, LMRequest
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
    if request.param in ("mlx-m4", "mlx-tiles", "mlx-compact", "mlx-experimental", "mlx-ring"):
        return load_backend(
            MODEL,
            backend="mlx",
            mlx_bits=8,
            mlx_cache_mib=128,
            m4_fusion=request.param == "mlx-m4",
            m4_int8_tiles=request.param == "mlx-tiles",
            m4_compact=request.param == "mlx-compact",
            m4_experimental=request.param == "mlx-experimental",
            m4_ring=request.param == "mlx-ring",
        )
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


def test_cached_alignment_matches_causal_replay_in_mixed_batch(backend, recording):
    if not hasattr(backend, "new_alignment_probe"):
        pytest.skip("This backend uses causal replay")
    requests = []
    for size, phrase in [(16000, "这是测试语音。"), (32000, "天气晴朗我们去散步。")]:
        ids = backend.encode_text(phrase * 9)
        requests.append(
            LMRequest(
                backend.new_cache(),
                backend.prompt.before_audio,
                backend.encode_audio(recording[:size]),
                backend.prompt.after_audio + ids[:-2],
                draft=ids[-2:],
                probe=backend.new_alignment_probe(ids),
            )
        )
    backend.forward_batch(requests)
    for req in requests:
        ids = req.text[len(backend.prompt.after_audio) :] + req.draft
        n = len(req.audio)
        backend.crop(req.cache, len(backend.prompt.before_audio) + n)
        assert req.probe.read((ids[0] + 1,) + ids[1:], n) is None
        assert req.probe.read(ids, n + 1) is None
        # The token at the end is predicted by the preceding position.
        end = ids[:-5]
        cached = req.probe.read(end, n)
        np.testing.assert_array_equal(cached, req.probe.read(end[:-1] + (end[-1] + 1,), n))
        replay = backend.audio_attention(req.cache, end, n)
        assert cached.shape == replay.shape
        assert np.linalg.norm(cached - replay) / np.linalg.norm(replay) < 0.05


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


def test_real_text_alignment_uses_actual_projected_boundary(backend, recording):
    stream = Stream(
        backend,
        StreamConfig(
            segment_ms=8000,
            overlap_ms=4000,
            window_chunks=4,
            rollback_tokens=2,
            text_alignment="attention",
            draft_tokens=4,
        ),
    )
    events = stream.feed(np.resize(recording, 8 * 16000))
    assert not events[-1].final
    (end,) = stream.feed(np.zeros(320, dtype=np.int16))
    boundary = end.handoff.alignment
    assert boundary.audio_cut == 52 and end.handoff.retained_windows == 1
    assert 0 <= boundary.cut <= len(end.token_ids)
    assert abs(boundary.cut - boundary.lexical_cut) <= 3
    assert stream._decoder.probe is None
    (tail,) = stream.finish()
    assert tail.stats.replayed_audio == tail.stats.evicted_audio == 52
    assert tail.context_tokens == len(end.token_ids) - boundary.cut


def test_mlx_cumulative_attention_windows(backend, recording):
    """A single utterance spanning >2 attention windows, including a partial CNN block."""
    if not backend.name.startswith("mlx/"):
        pytest.skip("The cumulative strategy uses MLX")
    encoder = backend.encoder
    pcm = np.resize(recording, 17 * 16000 + 6080)
    short = pcm[:35200]
    np.testing.assert_array_equal(
        _numpy(encoder.encode_full(short)), _numpy(backend.encode_audio(short))
    )
    blocks, valid = encoder._features(pcm, None, full=True)
    assert valid == 17 * 13 + 5
    x = encoder._conv(blocks).reshape(-1, encoder.dim)[:valid]
    width = 8 * 13
    individual = np.concatenate(
        [
            _numpy(encoder._project(x[i : i + width], min(width, valid - i), None))
            for i in range(0, valid, width)
        ]
    )
    batched = _numpy(encoder.encode_full(pcm))
    assert batched.shape == (226, 1024)
    rel = np.linalg.norm(batched - individual) / np.linalg.norm(individual)
    assert rel < 0.005


def test_mlx_cumulative_matches_hf_projection(backend, recording):
    """Check full-waveform preprocessing, all 8 s windows and a short tail against HF."""
    if not backend.name.startswith("mlx/") or find_spec("torch") is None:
        pytest.skip("Requires both MLX and PyTorch")
    pcm = np.resize(recording, 17 * 16000 + 6080)
    projected = _numpy(backend.encoder.encode_full(pcm))
    reference = load_backend(MODEL, backend="torch", device="cpu")
    hf = _numpy(reference.encode_audio(pcm))
    assert projected.shape == hf.shape == (226, 1024)
    cos = np.vdot(projected, hf) / (np.linalg.norm(projected) * np.linalg.norm(hf))
    print(f"Full encoder MLX FP16 vs HF FP32: cosine={cos:.6f}")
    assert cos > 0.995


def test_real_draft_verification_and_rejection(backend, recording):
    # Try a known-good draft and then corrupt its first ID. Both requests use
    # the same current waveform, so the fallback can be checked against greedy.
    pcm = recording[:64000]
    base = Decoder(backend).step(pcm, (), 32, seal=True)
    assert base.tokens and not base.limit_hit
    draft = base.tokens[:4]
    matched = Decoder(backend).step(pcm, (), 32, seal=True, draft=draft)
    assert matched.tokens == base.tokens
    assert matched.accepted_tokens == len(draft)
    alternate = (draft[0] + 1,) + draft[1:]
    rejected = Decoder(backend).step(pcm, (), 32, seal=True, draft=alternate)
    assert rejected.tokens == base.tokens
    assert rejected.accepted_tokens == 0
    assert rejected.draft_tokens == len(draft)
    if not getattr(backend, "continuation_draft_limit", 0):
        assert rejected.retry_tokens == 0
    elif len(draft) == 4 and alternate[0] != draft[1]:
        assert rejected.retry_tokens == rejected.retry_accepted == 2


def test_real_branch_batch_matches_replay_and_keeps_parent(backend, recording):
    """The parent has stale, unrelated text after the fork. No branch may see it."""
    pcm = recording[:32000]
    audio = backend.encode_audio(pcm)
    head, text = backend.prompt.before_audio, backend.prompt.after_audio
    offset = len(head) + len(text) + len(audio)
    cache = backend.new_cache()
    words = backend.encode_text("你好世界")
    assert len(words) >= 2
    rows = backend.verify_draft(cache, head, audio, text, words, top_k=4)
    paths = [(token,) for token, _ in rows[0] if token not in backend.prompt.eos][:2]
    assert len(paths) == 2
    scores = backend.branch_next(cache, offset, paths, 4)
    for path, row in zip(paths, scores, strict=True):
        fresh = backend.new_cache()
        expected = backend.forward(fresh, head, audio, text + path, top_k=4)
        # Compare the highest scoring continuation while allowing for FP16 rounding.
        token, lp = expected[0]
        assert dict(row)[token] == pytest.approx(lp, abs=0.2)
        second = backend.forward(fresh, (), None, (token,), top_k=4)
        anchor = (token, second[0][0])
        joined = backend.branch_score(cache, offset, paths, anchor)
        assert joined[paths.index(path)] == pytest.approx(lp + second[0][1], abs=0.35)
    length = cache[0].offset if backend.name.startswith("mlx/") else cache.get_seq_length()
    assert length == offset + len(words)


def test_real_local_review_after_draft_rejection(backend, recording):
    decoder = Decoder(backend)
    config = LocalReview(3, 4, ((-1,),), final=True)
    step = decoder.step(recording[:32000], (), 32, seal=True, draft=(0, 0), review=config)
    assert step.tokens and step.accepted_tokens == 0
    assert step.beam_searched and step.beam_ms > 0 and not step.extra_rollback
    cache = decoder.cache
    length = cache[0].offset if backend.name.startswith("mlx/") else cache.get_seq_length()
    assert length == len(backend.prompt.before_audio) + step.encoded_audio


def test_real_fusion_posteriors_and_draft_cache(backend, recording):
    cfg = StreamConfig(
        chunk_ms=200, window_chunks=10, commit_ms=1000, fusion_rounds=4, draft_tokens=8
    )
    stream = Stream(backend, cfg)
    stable = ""
    proposed = 0
    seen = 0
    for i, samples in enumerate(np.split(recording[:32000], 10)):
        (event,) = stream.feed(samples)
        stats = event.stats
        assert stats.fusion.rounds == min(i, 4)
        assert not stats.extra_rollback and not stats.beam_searched
        assert event.text.startswith(stable)
        if (i + 1) % 5:
            assert stable == event.stable_text and not stats.fusion.proposed
        stable = event.stable_text
        proposed += stats.draft_tokens
        rows = stream.tail_probabilities()
        assert len(rows) == stats.fusion.rows == stats.generated_tokens
        for pos, row in rows.items():
            assert len(row) == cfg.top_k
            assert 0 < sum(p for _, p in row) <= 1.0001
            if not stats.fusion.changed:
                assert event.token_ids[pos] == row[0][0]
            seen += 1
    assert proposed and seen
    assert stream.finish()[0].text.startswith(stable)
    assert not stream.tail_probabilities()


def test_real_continuous_batch_matches_independent_caches(backend, recording):
    """Run an active decoder, add two unequal prefills, remove a middle row and reorder."""
    head, tail = backend.prompt.before_audio, backend.prompt.after_audio
    audio = backend.encode_audio(recording[:32000])
    draft = backend.encode_text("你好世界")
    live = [backend.new_cache() for _ in range(3)]
    serial = [backend.new_cache() for _ in range(3)]
    first = LMRequest(live[0], head, audio, tail).run(backend)
    assert first == LMRequest(serial[0], head, audio, tail).run(backend)

    def check(inputs):
        requests = [LMRequest(live[i], *args) for i, args in inputs]
        expected = [LMRequest(serial[i], *args).run(backend) for i, args in inputs]
        outputs = backend.forward_batch(requests)
        for op, out, ref in zip(requests, outputs, expected, strict=True):
            if not op.top_k:
                assert out == ref
            else:
                for row, target in zip(
                    out if op.draft else [out], ref if op.draft else [ref], strict=True
                ):
                    token, lp = target[0]
                    assert dict(row)[token] == pytest.approx(lp, abs=0.25)
        for a, b in zip(live, serial, strict=True):
            if backend.name.startswith("mlx/"):
                assert [x.offset for x in a] == [x.offset for x in b]
            else:
                assert a.get_seq_length() == b.get_seq_length()

    check(
        [
            (0, ((), None, (first,))),
            (1, (head, audio[:7], tail, draft, 5)),
            (2, (head, audio, tail + (first,), draft[:1], 3)),
        ]
    )
    for cache in (live[2], serial[2]):
        backend.crop(cache, len(head) + len(audio) + len(tail) + 1)
    check([(2, ((), None, draft, (), 4)), (0, ((), None, draft[:1], (), 4))])
    for i in (1, 0, 2):
        assert backend.forward(live[i], (), None, draft) == backend.forward(
            serial[i], (), None, draft
        )


def test_mlx_encoder_batch_preserves_independent_histories(backend, recording):
    if not backend.name.startswith("mlx/"):
        pytest.skip("MLX-specific packed audio encoder")

    from qwen_asr_streamkit.decoding import AudioRequest
    from qwen_asr_streamkit.encoder import EncoderCache

    samples = np.tile(recording, 2)
    sources = [samples, samples[::-1].copy(), 0.6 * samples]
    serial = [EncoderCache("exact") for _ in sources]
    live = [EncoderCache("exact") for _ in sources]
    probes = [[EncoderCache("exact") for _ in sources] for _ in sources]

    def requests(caches, lengths, refresh, keep=None):
        ops = []
        for i, seconds in enumerate(lengths):
            pcm = sources[i][: round(seconds * 16000)]
            if keep is not None and i != keep:
                pcm = -0.7 * pcm
            state = caches[i]
            state.begin(pcm, False)
            state.preview(refresh)
            ops.append(AudioRequest(pcm, state))
        return ops

    for lengths, refresh in [
        ([1, 2, 1], True),
        ([1.2, 2.6, 1.8], False),
        ([2, 3, 2], True),
        ([2.4, 3.4, 2.4], False),
    ]:
        refs = [r.run(backend) for r in requests(serial, lengths, refresh)]
        batch = backend.encode_batch(requests(live, lengths, refresh))
        for ref, actual, state in zip(refs, batch, live, strict=True):
            a, b = _numpy(actual), _numpy(ref)
            assert a.shape == b.shape
            # On M4 changing the GEMM row count (even by padding with zeros)
            # changes FP16 accumulation. Compare direction and energy separately.
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            assert np.vdot(a, b) / (na * nb) > 0.9995
            assert na / nb == pytest.approx(1, abs=0.01)
            assert len(state.layers) == backend.encoder.layers
        # At a fixed shape, changing all neighbours and their entire history
        # must leave every value of the selected stream bitwise identical.
        for i, states in enumerate(probes):
            isolated = backend.encode_batch(requests(states, lengths, refresh, keep=i))
            np.testing.assert_array_equal(_numpy(isolated[i]), _numpy(batch[i]))


@pytest.mark.parametrize("ready", [1, 2])
def test_mlx_rollover_prefill_matches_full_causal_replay(backend, recording, ready):
    if not hasattr(backend, "prefill_audio_kv"):
        pytest.skip("MLX overlap prefill")
    from dataclasses import replace

    cfg = StreamConfig(
        chunk_ms=200,
        window_chunks=5,
        segment_ms=3000,
        overlap_ms=2000,
        commit_ms=1000,
        preview_cache=True,
        draft_tokens=8,
    )
    fast = Stream(backend, replace(cfg, fast_rollover=True))
    replay = Stream(backend, cfg)
    pcm = np.tile(recording, 2)
    for i in range(20):
        block = pcm[i * 3200 : (i + 1) * 3200]
        expected, actual = replay.feed(block), fast.feed(block)
        if i == 9 or (i == 14 and ready == 2):
            assert fast.prepare_overlap() == 13
        if i == 15:
            assert actual[0].handoff.prepared_audio == 13 * ready
            assert actual[1].stats.replayed_audio == 13 * (2 - ready)
            assert expected[1].stats.replayed_audio == 26
            assert actual[1].token_ids == expected[1].token_ids
        assert [e.stable_text for e in actual] == [e.stable_text for e in expected]
    assert fast.finish()[0].token_ids == replay.finish()[0].token_ids


def test_mlx_preview_confirmation_and_exact_final(backend, recording):
    if not backend.name.startswith("mlx/"):
        pytest.skip("MLX-specific provisional KV")
    from dataclasses import replace

    cfg = StreamConfig(
        chunk_ms=200,
        commit_ms=1000,
        window_chunks=20,
        draft_tokens=8,
        rollback_tokens=1,
        text_refresh=1,
    )
    fast = Stream(backend, replace(cfg, preview_cache=True))
    full = Stream(backend, cfg)
    pcm = np.tile(recording, 4)
    seen_text = seen_audio = False
    for i in range(27):
        block = pcm[i * 3200 : (i + 1) * 3200]
        (preview,) = fast.feed(block)
        (reference,) = full.feed(block)
        s = preview.stats
        if (i + 1) % 5:
            seen_text |= s.cached_text_kv > 0
            seen_audio |= s.cached_encoder_kv > 0
        else:
            assert not s.cached_text_kv and not s.cached_encoder_kv
            assert preview.stable_text == reference.stable_text
    assert seen_audio and seen_text
    (last,) = fast.finish()
    assert last.end_ms == 5400 and last.stats is not None
    assert not last.stats.cached_text_kv and not last.stats.cached_encoder_kv
    assert last.text == full.finish()[0].text


def test_m4_mixed_prefixes_preserve_inserted_kv(backend, recording, monkeypatch):
    """Two reused prefixes, a new stream, and a continuation share a forward."""
    if "+m4-fused" not in backend.name:
        pytest.skip("Select mlx-m4, mlx-tiles or mlx-compact for the Metal kernel comparison")
    import mlx.core as mx

    head, tail = backend.prompt.before_audio, backend.prompt.after_audio
    ids = backend.encode_text("今天我们来做一个语音识别的测试")
    audio = backend.encode_audio(recording[:32000])

    def prepare():
        requests = []
        for n, length, extra in [(3, 7, 4), (9, 4, 5)]:
            prefix = ids[:length]
            cache = backend.new_cache()
            backend.forward(cache, head, audio[:n], tail + prefix)
            saved = backend.snapshot(cache, len(head) + n + len(tail), prefix)
            backend.crop(cache, len(head) + n)
            requests.append(
                LMRequest(cache, (), audio[n : n + extra], tail + ids[-2:], ids[:3], preview=saved)
            )
        live = backend.new_cache()
        backend.forward(live, head, audio, tail)
        return [
            requests[1],
            LMRequest(live, (), None, ids[:1]),
            LMRequest(backend.new_cache(), head, audio[:11], tail, ids[:4], 3),
            requests[0],
        ]

    actual, expected = prepare(), prepare()
    with monkeypatch.context() as patch:
        patch.setattr(backend, "fusion", None)
        reference = backend.forward_batch(expected)
    result = backend.forward_batch(actual)
    # A wider quantized matrix can use a different accumulation path. Check
    # the winning token and its score as in the normal continuous-batch test.
    for req, out, ref in zip(actual, result, reference, strict=True):
        if not req.top_k:
            assert out == ref
        else:
            for row, target in zip(out, ref, strict=True):
                token, lp = target[0]
                assert row[0][0] == token
                assert row[0][1] == pytest.approx(lp, abs=0.25)
    # Reused KV is independent of this forward's projection rounding.
    # Every layer must preserve it exactly, including the per-stream rotation.
    checks = []
    for a, b in zip(actual, expected, strict=True):
        for x, y in zip(a.cache, b.cache, strict=True):
            assert x.offset == y.offset
            if not a.preview:
                continue
            start = a.preview.start + len(a.audio)
            end = start + len(a.preview.ids)
            assert end < x.offset
            for left, right in zip(x.keys_and_values(), y.keys_and_values(), strict=True):
                checks.append(mx.array_equal(left[:, :, start:end], right[:, :, start:end]))
    assert all(mx.stack(checks).tolist())
