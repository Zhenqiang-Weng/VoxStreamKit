import numpy as np
import pytest

from qwen_asr_streamkit import StreamConfig
from qwen_asr_streamkit.decoding import TextKV
from qwen_asr_streamkit.encoder import EncoderCache, log_mel_frames


def test_incremental_mel_matches_full_with_reflection_and_louder_tail():
    rng = np.random.default_rng(10)
    pcm = rng.normal(0, 0.01, 64000).astype(np.float32)
    pcm[:550] = 0
    pcm[36000:] *= 90
    hann = np.hanning(401)[:-1].astype(np.float32)
    filters = rng.random((201, 8), dtype=np.float32)
    cache = EncoderCache("exact")
    for length in [100, 7213, 8000, 16000, 16105, 32000, 45432, 64000]:
        previous = 0 if cache.log_mel is None else len(cache.log_mel)
        cached = log_mel_frames(pcm[:length], filters, hann, cache)
        fresh = log_mel_frames(pcm[:length], filters, hann, None)
        np.testing.assert_allclose(cached, fresh, atol=1e-6)
        assert cache.mel_hits == previous
    assert cache.mel_hits == (45432 - 200) // 160 + 1


def test_cnn_cache_invalidates_from_first_changed_block():
    cache = EncoderCache("exact")
    runs = []

    def conv(x):
        runs.append(len(x))
        return x * 3

    x = np.arange(16).reshape(4, 2, 2)
    cache.convolution(x[:2], conv, np.concatenate)
    np.testing.assert_array_equal(cache.convolution(x[:3], conv, np.concatenate), x[:3] * 3)
    x[1, 0, 0] = -1
    np.testing.assert_array_equal(cache.convolution(x, conv, np.concatenate), x * 3)
    assert runs == [2, 1, 3] and cache.cnn_hits == 1
    x += 1
    np.testing.assert_array_equal(cache.convolution(x, conv, np.concatenate), x * 3)
    assert cache.cnn_hits == 0


def test_block_does_not_append_preview_to_encoder_kv():
    cache = EncoderCache("block")
    samples = np.zeros(48000)
    for length, current, history in [
        (8000, 7, 0),
        (16000, 13, 0),
        (24000, 7, 13),
        (32000, 13, 13),
        (32500, 7, 26),
    ]:
        block = cache.begin(samples[:length], seal=length == 32500)
        assert len(block) == length - history // 13 * 16000
        for i in range(3):
            new = np.full((1, 2, current, 4), length)
            k, v = cache.attention(i, new, -new, np.concatenate)
            assert k.shape[-2] == current + history and np.array_equal(k, -v)
            if history:
                assert k[0, 0, 0, 0] == 16000
        assert cache.kv_hits == history
    assert len(cache.layers) == 3


def test_text_snapshot_only_reuses_unmodified_ids_with_fresh_tail():
    state = TextKV(10, (1, 2, 3, 4), [])
    assert state.reusable((1, 2, 3), 1) == 2
    assert state.reusable((1, 5, 3), 1) == 0
    assert state.reusable((1, 2), 8) == 0
    assert state.reusable((1, 2, 3, 4, 5, 6), 1) == 4


@pytest.mark.parametrize(
    "options", [{"encoder_cache": "unsafe"}, {"text_refresh": 0}, {"text_kv": "unsafe"}]
)
def test_invalid_cache_modes(options):
    with pytest.raises(ValueError):
        StreamConfig(**options)
