import io
import sys
import wave
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from qwen_asr_streamkit.inputs import mic_packets, pcm_packets, wav_packets


def test_wav_including_short_last_packet(tmp_path):
    path = tmp_path / "sample.wav"
    audio = np.arange(641, dtype="<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(audio.tobytes())
    packets = list(wav_packets(path))
    assert list(map(len, packets)) == [320, 320, 1]
    np.testing.assert_array_equal(np.concatenate(packets), audio)


def test_wrong_sample_rate_is_rejected(tmp_path):
    path = tmp_path / "bad.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 8000, 0, "NONE", ""))
    with pytest.raises(ValueError, match="16 kHz"):
        list(wav_packets(path))


def test_pcm_reassembles_split_samples_and_rejects_truncation():
    class ShortReads(io.BytesIO):
        def read(self, n):
            return super().read(3)

    x = np.arange(99, dtype="<i2")
    np.testing.assert_array_equal(np.concatenate(list(pcm_packets(ShortReads(x.tobytes())))), x)
    with pytest.raises(ValueError, match="PCM16"):
        list(pcm_packets(io.BytesIO(b"x")))


@pytest.mark.parametrize("overflow", [False, True])
def test_microphone_queue_and_shutdown(monkeypatch, overflow):
    class Source:
        active = True

        def __init__(self, **options):
            self.callback = options["callback"]
            assert options["blocksize"] == 320 and options["samplerate"] == 16000

        def __enter__(self):
            for i in (1, 2):
                data = np.full(320, i, dtype=np.int16).tobytes()
                self.callback(data, 320, None, SimpleNamespace(input_overflow=overflow))
            return self

        def __exit__(self, *args):
            self.active = False

    fake = SimpleNamespace(RawInputStream=Source, PortAudioError=OSError)
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    stop = Event()
    packets = mic_packets(stop)
    if overflow:
        with pytest.raises(RuntimeError, match="overflow"):
            next(packets)
    else:
        assert np.all(next(packets) == 1)
        stop.set()
        (last,) = packets
        assert np.all(last == 2)
