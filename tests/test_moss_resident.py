import os
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from voxstreamkit.backends.moss_nano import MossNano, _overlap
from voxstreamkit.backends.moss_reference import encode_reference, read_reference
from voxstreamkit.backends.moss_resident import ResidentDecoder


def test_text_prefill_is_causal_after_the_cached_audio():
    decoder = ResidentDecoder.__new__(ResidentDecoder)
    decoder.past = ["past_key_0", "past_value_0"]
    decoder.embeddings = {}
    decoder.decoder = SimpleNamespace(run=lambda outputs, inputs: inputs)
    past = [np.zeros((1, 3, 12, 64), np.float32)] * 2
    feeds = decoder.forward(np.zeros((1, 3, 17), np.int32), past)
    assert feeds["positions"].tolist() == [[3, 4, 5]]
    assert feeds["blocked"][0, 0].tolist() == [
        [False, False, False, False, True, True],
        [False, False, False, False, False, True],
        [False, False, False, False, False, False],
    ]
    assert feeds["past_key_0"] is past[0]
    step = decoder.forward(np.zeros((1, 1, 17), np.int32), past)
    assert step["blocked"].shape == (1, 1, 1, 4)
    assert not step["blocked"].any()


def test_prefix_stops_before_text_and_reuses_only_aligned_rows():
    decoder = ResidentDecoder.__new__(ResidentDecoder)
    decoder.hits = decoder.misses = 0
    decoder.empty = []
    calls = []

    def forward(rows, cache):
        calls.append((rows.shape[1], len(cache)))
        return None, rows.copy()

    decoder.forward = forward
    rows = np.arange(23)[None, :, None]
    cache = []
    decoder.prefill(rows, 19, cache)
    rows[:, 19:] = -1
    _, suffix = decoder.prefill(rows, 19, cache)
    assert np.array_equal(cache[0], rows[:, :16])
    assert np.array_equal(suffix, rows[:, 16:])
    decoder.prefill(rows, 10, [])
    assert calls == [(16, 0), (7, 1), (7, 1), (23, 0)]
    assert (decoder.hits, decoder.misses) == (1, 1)


def test_frame_overlap_is_bounded_and_handles_cancel_and_failure():
    calls = []
    started = threading.Event()

    def frames():
        for i in range(5):
            calls.append(i)
            if i == 1:
                started.set()
            yield i
        raise ValueError("frame limit")

    with ThreadPoolExecutor(max_workers=1) as worker:
        output = _overlap(frames(), worker)
        assert next(output) == 0
        assert started.wait(2)
        output.close()
        assert calls == [0, 1]
        assert list(_overlap(iter(()), worker)) == []
        with pytest.raises(ValueError, match="frame limit"):
            list(_overlap(frames(), worker))
        assert list(_overlap(iter(range(6)), worker)) == list(range(6))


def write_reference(path, samples, rate=16000):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((samples.shape[1], 2, rate, 0, "NONE", "NONE"))
        wav.writeframes(samples.astype("<i2").tobytes())


def test_reference_segment_is_bounded_and_encoder_output_is_trimmed(tmp_path):
    path = tmp_path / "long.wav"
    samples = np.zeros((9 * 16000, 1))
    samples[16000 : 7 * 16000 : 2] = 8192
    write_reference(path, samples)
    codes = np.zeros((1, 76, 16), np.int32)
    codes[0, -1] = -1

    def load(file):
        assert file == tmp_path / "moss_audio_tokenizer_encode.onnx"

        def run(names, inputs):
            assert names == ["audio_codes", "audio_code_lengths"]
            assert inputs["input_lengths"].tolist() == [288000]
            x = inputs["waveform"]
            assert x.shape == (1, 2, 288000) and x.dtype == np.float32
            assert np.array_equal(x[0, 0], x[0, 1])
            assert np.array_equal(x[0, 0, ::3], samples[16000:112000, 0] / 32768)
            return codes, np.array([75], np.int32)

        return SimpleNamespace(run=run)

    ref = encode_reference(path, 1, tmp_path, load)
    assert ref.shape == (75, 16) and not np.shares_memory(codes, ref)
    codes[0, 0, 0] = 1024
    with pytest.raises(ValueError, match="audio codes"):
        encode_reference(path, 1, tmp_path, load)


def test_reference_rejects_bad_offsets_quiet_and_truncated_wav(tmp_path):
    path = tmp_path / "sample.wav"
    audio = np.zeros((96000, 2))
    write_reference(path, audio, 48000)
    for start in (-1, float("nan"), float("inf"), 0.1, 0):
        with pytest.raises(ValueError):
            read_reference(path, start)
    audio[::2, 1] = 3000
    write_reference(path, audio, 48000)
    ref = read_reference(path)
    assert np.array_equal(ref[0], audio.T / 32768)
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="Truncated"):
        read_reference(path)


def test_reference_works_across_languages_and_explicit_voice_wins():
    model = MossNano.__new__(MossNano)
    model.voices = {"reference": object(), "Ava": object()}
    model.default_voice = "reference"
    model.tokenizer = SimpleNamespace(encode=list)
    model.empty = {}
    model.resident = None
    voices = []

    def frames(ids, voice, rng, endpoint):
        voices.append(voice)
        return iter(())

    model._frames = frames
    for language, voice in [("en", None), ("ja", None), ("en", "Ava"), ("zh", None)]:
        list(model.stream("test", language, voice))
    assert voices == ["reference", "reference", "Ava", "reference"]
    model.close()
    assert "reference" not in model.voices
    assert model.default_voice is None


@pytest.mark.skipif(
    "moss" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(",")
    or not os.getenv("VOXSTREAMKIT_TTS_RESIDENT"),
    reason="requires local original and prepared Nano weights",
)
def test_resident_matches_original_across_switches_and_cancellation():
    cases = [
        ("Hello, this is a short test.", "en", None),
        ("まだ使えますか？", "ja", None),
        ("We are back.", "en", None),
        ("我们出发吧。", "zh", None),
        ("A different voice.", "en", "Bella"),
        ("Can you hear me?", "en", "Ava"),
    ]

    def synthesize(folder, resident):
        model = MossNano(folder, threads=2)
        try:
            assert bool(model.resident) == resident
            packets = model.stream("A cancelled sentence.", "en")
            next(packets)
            packets.close()
            result = [list(islice(model.stream(*case), 60)) for case in cases]
            assert all(0 < len(audio) < 60 for audio in result)
            if resident:
                assert len(model.prefixes) == 3
                assert model.resident.hits >= 2
            return result
        finally:
            model.close()
            if resident:
                assert not model.prefixes and not model.resident.pinned_bytes

    expected = synthesize(os.getenv("VOXSTREAMKIT_TTS_MODEL", "models"), False)
    assert synthesize(os.environ["VOXSTREAMKIT_TTS_RESIDENT"], True) == expected
