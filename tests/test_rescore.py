import pytest

from qwen_asr_streamkit import StreamConfig
from qwen_asr_streamkit.rescore import TailScorer

EOS = ((0, -0.01), (8, -5.1))


def fail(*args):
    pytest.fail("unexpected model call")


def test_hotword_can_replace_a_close_alternative_only_in_mutable_tail():
    scorer = TailScorer({0}, ((1, 3),), 1.5, 0, 2, 4)
    fresh = ((2, -0.25), (3, -1.35))
    assert scorer.generate((1,), fresh, 10, lambda _: EOS) == (2,)
    # No changes to a token the caller has already published.
    assert scorer.finalize((1, 2), (1, 2), fail, fail)[0] == (1, 2)
    restarted = []

    def restart(ids):
        restarted.append(ids)
        return EOS

    out, revision = scorer.finalize((1,), (1, 2), restart, fail)
    assert restarted == [(1, 3)] and out == (1, 3) and revision.changed


def test_history_is_a_bounded_prior_and_invalidated_on_divergence():
    scorer = TailScorer({0}, (), 0, 0.5, 2, 3)
    scorer.generate((11,), ((2, -0.001), (3, -8)), 4, lambda _: EOS)
    fresh = ((3, -0.68), (2, -0.71))
    assert scorer.rank((11,), fresh)[0].token == 2
    assert scorer.rank((12,), fresh)[0].token == 3
    assert scorer.rank((11,), ((3, -0.1), (2, -3)))[0].token == 3
    assert scorer.rank((11,), EOS)[0].token == 0
    scorer.reset()
    assert not scorer.rows and scorer.rank((11,), fresh)[0].token == 3


def test_only_topk_tokens_can_win_and_a_bad_branch_loses():
    scorer = TailScorer({0}, ((9,),), 5, 0, 2, 2)
    assert scorer.generate((), ((1, -0.4), (2, -0.7)), 5, lambda _: EOS) == (1,)
    ids, revision = scorer.finalize((), (1,), lambda _: ((0, -1.1), (4, -1.2)), fail)
    assert ids == (1,) and not revision.changed and revision.candidates == 2


def test_cached_rows_stop_at_rollback_plus_eos_and_cap_resets():
    scorer = TailScorer({0}, (), 0, 0.2, 2, 2)
    tokens = iter([((i, -0.4), (8, -1.5)) for i in range(2, 7)] + [EOS])
    scorer.generate((), ((1, -0.1), (8, -3)), 10, lambda _: next(tokens))
    assert list(scorer.rows) == [4, 5, 6]
    assert scorer.generate((), ((1, -0.1), (8, -3)), 1, fail) == (1,)
    assert not scorer.rows


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hotwords": "hello"},
        {"top_k": 1},
        {"top_k": 255},
        {"history_weight": 2.0},
        {"hotwords": ("<|audio_end|>",)},
        {"rescore": True, "rollback_tokens": 0},
    ],
)
def test_invalid_rescoring_args(kwargs):
    with pytest.raises(ValueError):
        StreamConfig(**kwargs)
