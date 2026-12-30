"""Exercise the streaming commit boundary and local search without ML dependencies."""

import numpy as np
import pytest

from qwen_asr_streamkit import Stream, StreamConfig
from qwen_asr_streamkit.beam import LocalReview
from qwen_asr_streamkit.decoding import Prompt


class BranchModel:
    prompt = Prompt((1,), (2,), frozenset({0}), 512)

    def __init__(self, targets, *, strong=False, right=-0.01):
        self.targets = iter(targets)
        self.strong = strong
        self.right = right
        self.batches = []
        self.anchors = []
        self.widths = []

    new_cache = staticmethod(list)
    join_audio = staticmethod(np.concatenate)

    @staticmethod
    def encode_audio(pcm):
        return np.ones((1, 1))

    @staticmethod
    def decode(ids):
        return bytes(ids).decode(errors="replace")

    @staticmethod
    def crop(cache, length):
        assert length <= len(cache)
        del cache[length:]

    def prediction(self, token, k):
        if not k:
            return token
        if token == ord("a") and not self.strong:
            return ((token, -0.62), (ord("x"), -0.8), (113, -5), (114, -6))[:k]
        return ((token, -0.01), (0 if token else 98, -5))

    def forward(self, cache, head, audio, text, *, top_k=0):
        if audio is not None:
            self.tokens = iter(next(self.targets))
            cache.extend((*head, *audio[:, 0], *text))
        else:
            cache.extend(text)
        return self.prediction(next(self.tokens, 0), top_k)

    def verify_draft(self, cache, head, audio, text, draft, *, top_k=0):
        self.widths.append(top_k)
        cache.extend((*head, *audio[:, 0], *text, *draft))
        self.tokens = iter(next(self.targets))
        rows = []
        for token in (*draft, None):
            value = next(self.tokens, 0)
            rows.append(self.prediction(value, top_k))
            if value != token:
                # Invalid rows after a mismatch must never influence the beam.
                return tuple(rows + [None] * (len(draft) + 1 - len(rows)))
        raise AssertionError("Missing continuation")

    def branch_next(self, cache, offset, paths, width):
        assert len(paths) <= width
        self.batches.append((tuple(cache[:offset]), paths))
        return [
            ((ord("y" if len(p) == 1 else "z"), -0.01), (0, -5))
            if p[0] == ord("x")
            else ((ord("b" if len(p) == 1 else "c"), -0.01), (0, -5))
            for p in paths
        ]

    def branch_score(self, cache, offset, paths, anchor):
        self.anchors.append(anchor)
        return [self.right if p == tuple(b"xyz") else -10 for p in paths]


@pytest.mark.parametrize("width", [2, 3, 4])
def test_width_and_scored_right_context_can_reverse_greedy(width):
    model = BranchModel([])
    rows = [model.prediction(c, width) for c in b"abcde\0"]
    # Only the continuation makes the less likely first token competitive.
    rows[1] = ((98, -1.2), (99, -1.3))
    rows[2] = ((99, -1.2), (98, -1.3))
    review = LocalReview(width, 4, (), False)
    result = review.apply(model, [1, 8, 2, 97], 3, tuple(b"abcde"), rows)
    assert result.searched and result.changed
    assert result.tokens == tuple(b"xyzde") and not result.extra_rollback
    assert len(model.batches) == 2 and len(model.batches[0][1]) == width
    assert all(prefix == (1, 8, 2) for prefix, _ in model.batches)
    assert model.anchors == [tuple(b"de")]
    model.right = -10
    retained = review.apply(model, [], 0, tuple(b"abcde"), rows)
    assert retained.searched and not retained.changed
    assert retained.tokens == tuple(b"abcde")


def test_window_is_bounded_and_high_confidence_revision_can_delay_commit():
    model = BranchModel([], strong=True)
    ids = tuple(b"0123456789")
    rows = [model.prediction(c, 2) for c in (*ids, 0)]
    for old, extra in [(b"abcdefghij", 0), (b"01abcdefgh", 4), (b"01234x", 1), (b"012", 0)]:
        review = LocalReview(1, 4, (tuple(old),), False)
        result = review.apply(model, [], 0, ids, rows)
        assert result.extra_rollback == extra and not result.searched
    assert not LocalReview(4, 4, (), False).apply(model, [], 0, ids, rows).searched


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_only_confirmation_updates_can_review_new_tokens(width):
    model = BranchModel([b"hxbcde"] * 4 + [b"habcde"] + [b"123456"] * 5)
    config = StreamConfig(
        chunk_ms=200,
        window_chunks=5,
        commit_ms=1000,
        adaptive_rollback=True,
        beam_size=width,
        draft_tokens=8,
    )
    stream = Stream(model, config)
    events = stream.feed(np.zeros(32000))
    assert model.widths == [0, 0, 0, max(2, width), 0, 0, 0, 0, max(2, width)]
    assert events[4].text == "habcde" and events[4].stable_text == "h"
    assert events[4].stats.accepted_tokens == 1 and events[4].stats.extra_rollback == 1
    assert events[4].stats.beam_searched == (width > 1)
    assert all(not e.stats.beam_searched for i, e in enumerate(events) if i != 4)
    assert [e.stable_text for e in events] == [""] * 4 + ["h"] * 5 + ["h12"]
    assert stream._decoder.cache == [1, 1, 1]
    assert stream.finish()[0].stable_text == "h123456"
    assert not stream.finish()


def test_capped_generation_skips_search_and_final_partial_can_use_eos_anchor():
    model = BranchModel([b"abcde", b"abc"])
    cfg = StreamConfig(beam_size=2, max_new_tokens=5)
    stream = Stream(model, cfg)
    (first,) = stream.feed(np.zeros(16001))
    assert first.stats.limit_hit and not first.stats.beam_searched
    (last,) = stream.finish()
    assert last.final and last.stats.beam_searched and last.stable_text == last.text
    assert last.text.startswith(first.stable_text) and model.anchors == [(0,)]


def test_review_history_does_not_cross_rollover():
    model = BranchModel([b"abcd", b"abce", b"12345"], strong=True)
    cfg = StreamConfig(beam_size=2, segment_ms=2000, overlap_ms=1000)
    out = Stream(model, cfg).feed(np.zeros(48000))
    assert out[-1].segment == 1 and out[-1].stable_text == "1"
    assert not out[-1].stats.beam_searched


@pytest.mark.parametrize(
    "args",
    [
        dict(beam_size=0),
        dict(beam_size=5),
        dict(beam_size=2, rollback_tokens=0),
        dict(adaptive_rollback=True, text_kv="shift"),
        dict(beam_size=2, hotwords=("你好",)),
        dict(beam_size=2, rescore=True),
    ],
)
def test_invalid_review_settings(args):
    with pytest.raises(ValueError):
        StreamConfig(**args)
