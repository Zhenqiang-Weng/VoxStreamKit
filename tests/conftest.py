"""Controlled per-stream predictions for scheduler and transport tests."""

from threading import get_ident

import numpy as np
import pytest

from qwen_asr_streamkit.decoding import Prompt


class _Cache(list):
    pass


class _Echo:
    name = "echo"
    prompt = Prompt((1,), (2,), frozenset({0}), 2048)
    new_cache = _Cache
    join_audio = staticmethod(np.concatenate)

    def __init__(self):
        self.threads = set()
        self.batches = []
        self.inputs = []

    def encode_audio(self, pcm):
        self.threads.add(get_ident())
        self.inputs.append(len(pcm))
        return np.array([[int(pcm[0] * 32768)]])

    def forward(self, cache, head, audio, text):
        self.threads.add(get_ident())
        if audio is not None:
            cache.extend((*head, *audio[:, 0]))
            code = int(audio[-1, 0])
            cache.tokens = iter([code] * (5 if code == ord("A") else 1))
        cache.extend(text)
        return next(cache.tokens, 0)

    def forward_batch(self, requests):
        self.batches.append(tuple(r.audio is None for r in requests))
        assert len({id(r.cache) for r in requests}) == len(requests)
        return [r.run(self) for r in requests]

    def crop(self, cache, length):
        del cache[length:]

    def decode(self, ids):
        return "".join(map(chr, ids))


@pytest.fixture
def echo():
    return _Echo()
