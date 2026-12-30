"""Posterior interpolation, prefix alignment and independent confirmation timing."""

from math import log

import numpy as np
import pytest

from qwen_asr_streamkit import Stream, StreamConfig
from qwen_asr_streamkit.decoding import Prompt
from qwen_asr_streamkit.fusion import PosteriorFusion

A, X = ord("a"), ord("x")


def distribution(token, probability=0.95):
    rival = X if token == A else A
    return ((token, log(probability)), (rival, log(1 - probability)))


class Model:
    prompt = Prompt((1,), (2,), frozenset({0}), 1024)
    join_audio = staticmethod(np.concatenate)
    new_cache = staticmethod(list)

    def __init__(self, script=(), penalty=0):
        self.script = iter(script)
        self.penalty = penalty
        self.branches = []

    @staticmethod
    def encode_audio(pcm):
        return np.ones((1, 1))

    @staticmethod
    def decode(tokens):
        return bytes(tokens).decode(errors="replace")

    @staticmethod
    def crop(cache, length):
        assert length <= len(cache)
        del cache[length:]

    def forward(self, cache, head, audio, text, *, top_k):
        assert top_k == 5
        if audio is not None:
            cache.extend((*head, *audio[:, 0], *text))
            self.current = iter(next(self.script))
        else:
            cache.extend(text)
        return distribution(next(self.current, 0), 0.65)

    def verify_draft(self, cache, head, audio, text, draft, *, top_k):
        assert top_k == 5
        cache.extend((*head, *audio[:, 0], *text, *draft))
        self.current = iter(next(self.script))
        out = []
        for proposal in (*draft, None):
            t = next(self.current, 0)
            out.append(distribution(t, 0.65))
            if t != proposal:
                return tuple(out + [None] * (len(draft) + 1 - len(out)))

    def branch_score(self, cache, offset, paths, anchor):
        self.branches.append((offset, paths, anchor))
        return [-self.penalty]


def observe(memory, model, token, confidence, ready=0, prefix=()):
    rows = [distribution(token, confidence), ((0, 0.0),)]
    return memory.update(model, [], 17, prefix, (token,), rows, ready)


@pytest.mark.parametrize("rounds,expected", [(3, A), (4, A), (5, X)])
def test_history_is_exactly_the_last_n_raw_updates(rounds, expected):
    model = Model()
    memory = PosteriorFusion(rounds, 5)
    for t, p in [(X, 0.95)] * 2 + [(A, 0.55)] * 3:
        observe(memory, model, t, p)
    ids, stats = observe(memory, model, A, 0.68, 1)
    assert ids == (expected,)
    assert stats.rounds == len(memory.history) == rounds
    assert stats.matched == 1 and stats.changed == (expected == X)
    # The raw distribution remains intact even after a replacement.
    assert memory.probabilities()[0][0] == (A, pytest.approx(0.68))


def test_old_top_one_votes_alone_are_insufficient_and_new_audio_can_veto():
    for old, current, penalty, proposed in [
        (0.51, 0.65, 0, False),
        (0.95, 0.99, 0, False),
        (0.95, 0.55, 10, True),
    ]:
        memory, model = PosteriorFusion(4, 5), Model(penalty=penalty)
        for _ in range(4):
            observe(memory, model, X, old)
        ids, stats = observe(memory, model, A, current, 1)
        assert ids == (A,) and stats.proposed == proposed and not stats.changed


def test_alignment_uses_exact_conditioning_across_changing_prefix_length():
    memory, model = PosteriorFusion(4, 5), Model()
    for _ in range(3):
        memory.update(model, [], 10, (), (65, X), [distribution(65), distribution(X)], 0)
    _, wrong = observe(memory, model, A, 0.55, 1, prefix=(66,))
    ids, right = observe(memory, model, A, 0.55, 1, prefix=(65,))
    assert not wrong.matched and ids == (X,) and right.changed
    assert model.branches == [(17, [(X,)], (0,))]
    memory.reset()
    assert not memory.probabilities() and not memory.history


@pytest.mark.parametrize("adaptive", [False, True])
def test_draft_mismatch_rescored_only_at_commit_without_moving_its_boundary(adaptive):
    model = Model([b"xbcde"] * 4 + [b"abcde"])
    config = StreamConfig(
        chunk_ms=200,
        window_chunks=5,
        commit_ms=1000,
        draft_tokens=8,
        fusion_rounds=4,
        adaptive_rollback=adaptive,
    )
    stream = Stream(model, config)
    events = stream.feed(np.zeros(16000))
    assert [e.stats.fusion.rounds for e in events] == [0, 1, 2, 3, 4]
    assert all(not e.stats.fusion.proposed and not e.stable_text for e in events[:-1])
    last = events[-1]
    assert last.stats.accepted_tokens == 0
    assert last.stats.extra_rollback == int(adaptive)
    if adaptive:
        assert not last.stable_text and not model.branches
        assert stream.last_fusion_decision is None
    else:
        assert last.text == "xbcde" and last.stable_text == "x"
        assert model.branches == [(3, [(X,)], tuple(b"bc"))]
        decision = stream.last_fusion_decision
        assert (decision.position, decision.original, decision.alternate) == (0, A, X)
        assert decision.log_gain > 0 and decision.right_delta is not None
    assert stream.tail_probabilities()[0][0][0] == A
    assert stream._decoder.cache == [1, 1]
    assert stream.finish()[0].text == last.text
    assert stream.last_fusion_decision is None
    assert not stream.finish()


def test_partial_final_uses_eos_but_never_changes_a_committed_prefix():
    model = Model([b"hxxxx", b"x", b"x", b"x", b"a"])
    cfg = StreamConfig(chunk_ms=200, fusion_rounds=3, rollback_tokens=4)
    s = Stream(model, cfg)
    updates = s.feed(np.zeros(4 * 3200 + 37))
    assert all(e.stable_text == "h" for e in updates)
    (last,) = s.finish()
    assert last.final and last.stable_text == "hx"
    assert last.stats.fusion.changed and model.branches[-1][-1] == (0,)


def test_cache_emptied_at_rollover_and_capped_outputs_do_not_rescore():
    model = Model([b"xx", b"xx", b"aa", b"aa"])
    cfg = StreamConfig(
        chunk_ms=200,
        segment_ms=600,
        overlap_ms=200,
        max_new_tokens=2,
        rollback_tokens=1,
        fusion_rounds=5,
    )
    events = Stream(model, cfg).feed(np.zeros(4 * 3200))
    assert events[-2].handoff is not None
    assert [e.stats.fusion.rounds for e in events if e.stats] == [0, 1, 2, 0]
    assert all(e.stats.limit_hit for e in events if e.stats) and not model.branches


@pytest.mark.parametrize(
    "options",
    [
        dict(fusion_rounds=1),
        dict(fusion_rounds=6),
        dict(fusion_rounds=3, text_kv="shift"),
        dict(fusion_rounds=4, rescore=True),
        dict(fusion_rounds=4, hotwords=("测试",)),
        dict(fusion_rounds=5, beam_size=2),
    ],
)
def test_invalid_fusion_settings(options):
    with pytest.raises(ValueError, match="fusion|Fusion"):
        StreamConfig(**options)
