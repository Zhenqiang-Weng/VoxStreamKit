"""Policy tests do not need MLX, vLLM, weights or speech."""

from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.official_mlx import CumulativeStream
from benchmarks.realtime import play
from qwen_asr_streamkit.decoding import Prompt


class ScriptedModel:
    prompt = Prompt((101,), (102,), frozenset([0]), 10000)

    def __init__(self, suffixes):
        self.outputs = iter(suffixes)
        self.encoder = SimpleNamespace(encode_full=self.capture)
        self.audio = []
        self.prefills = []
        self.caches = []

    def capture(self, pcm):
        self.audio.append(pcm.copy())
        return np.empty((len(pcm) // 1600, 4))

    def new_cache(self):
        fresh = iter((*self.encode_text(next(self.outputs)), 0))
        self.caches.append(fresh)
        return fresh

    def forward(self, cache, head, audio, text):
        if audio is not None:
            assert head == (101,) and text[0] == 102
            self.prefills.append(self.decode(text[1:]))
        return next(cache)

    @staticmethod
    def encode_text(text):
        return tuple(map(ord, text))

    @staticmethod
    def decode(tokens):
        return "".join(map(chr, tokens))


def test_cumulative_history_and_official_prefix_across_splits():
    backend = ScriptedModel(["可全部替换的第一句", "这是第二轮的输出", "第三轮的新输出", "尾"])
    state = CumulativeStream(backend)
    x = np.arange(3 * 32000 + 187, dtype=np.int16)
    rows = state.feed(x[:12000]) + state.feed(x[12000:]) + state.finish()
    assert len(backend.caches) == len(rows) == 4
    for end, pcm in zip([32000, 64000, 96000, len(x)], backend.audio, strict=True):
        np.testing.assert_array_equal(pcm, x[:end].astype(np.float32) / 32768)
    assert backend.prefills == ["", "", "这是第", "这是第第三"]
    assert rows[-1].text == "这是第第三尾"
    assert rows[-1].end_ms == len(x) / 16
    assert all(r.stats.cached_audio == 0 for r in rows)
    assert [r.final for r in rows] == [False, False, False, True]
    assert state.finish() == []
    with pytest.raises(RuntimeError):
        state.feed(x)


def test_short_prefix_full_boundary_and_generation_limit():
    backend = ScriptedModel(["甲乙丙", "丁"])
    state = CumulativeStream(backend, unfixed=0, max_new_tokens=2)
    first, second = state.feed(np.zeros(64000))
    assert first.stats.limit_hit and first.text == "甲乙"
    assert not second.stats.limit_hit and second.text == "丁"
    assert backend.prefills == ["", ""]
    (last,) = state.finish()
    assert last.stats is None and last.final and last.text == second.text
    assert len(backend.caches) == 2


def test_partial_tail_has_upstream_one_token_minimum():
    backend = ScriptedModel(["甲乙", "丙"])
    state = CumulativeStream(backend, unfixed=0)
    state.feed(np.zeros(32001))
    assert state.finish()[0].text == "甲丙"


def test_prefix_respects_token_boundary():
    backend = ScriptedModel([])
    state = CumulativeStream(backend, unfixed=0, rollback_tokens=1)
    state.raw = "你好"
    backend.encode_text = lambda s: tuple(s.encode("utf-8"))
    backend.decode = lambda ids: bytes(ids).decode("utf-8", errors="replace")
    assert state._prefix(False) == "你"


def test_observer_after_return_receives_all_events():
    backend = ScriptedModel(["甲", "乙"])
    samples = np.zeros(36000, dtype=np.int16)
    observed = []
    rows = play(CumulativeStream(backend), samples, paced=False, observe=observed.append)
    assert observed == [row[0] for row in rows]
    assert [row[1] for row in rows] == [2.0, 2.25]


def test_first_correct_can_be_revised_and_missing_initial_is_not_substituted():
    from benchmarks.score_strategy import initials

    rows = [
        dict(end_ms=end, ready_ms=ready, text=text, stable=text if final else "", final=final)
        for end, ready, text, final in [
            (200, 300, "你", False),
            (400, 500, "拟", False),
            (600, 730, "你好", False),
            (800, 920, "你好安定", True),
        ]
    ]
    parts = [("a", 100, "你好"), ("b", 650, "约定")]
    points, edits, n = initials(rows, parts, "s", "p")
    assert n == 4 and edits["S"] == 1
    assert points[0]["first_correct_ms"] == 200
    assert points[0]["first_settled_ms"] == 630
    assert points[0]["wait_chunk_ms"] == 100
    assert points[0]["extra_audio_ms"] == 400
    assert points[0]["return_lag_ms"] == 130
    assert points[1]["status"] == "mismatch" and points[1]["first_correct_ms"] is None
    pre, _, _ = initials(rows, [("a", 700, "你好安定")], "s", "p")
    assert pre[0]["status"] == "before_voice"


def test_paired_uses_intersection_and_within_utterance_deltas():
    from benchmarks.score_strategy import paired

    rows = [
        dict(
            source="A",
            clip=i,
            policy=p,
            status="matched" if delay else "mismatch",
            first_settled_ms=delay,
            first_correct_ms=delay,
            wait_chunk_ms=100,
            extra_audio_ms=0,
            return_lag_ms=delay - 100 if delay else None,
        )
        for p, times in [("a", [500, 2500, None, 1000]), ("b", [100, 2400, 700, None])]
        for i, delay in enumerate(times)
    ]
    pairs = paired(rows, ["a", "b"])
    assert pairs["a"]["n"] == pairs["b"]["n"] == 2
    assert pairs["b"]["faster_settled"] == 2
    assert pairs["b"]["median_settled_saved_ms"] == 250


def test_partial_tail_excluded_from_deadlines_but_included_in_memory_and_rtf():
    from benchmarks.score_strategy import cost_summary

    steps = [
        dict(
            source="A",
            end_ms=end,
            chunk_ms=200,
            partial=partial,
            wall_ms=wall,
            lag_ms=lag,
            queue_ms=lag - wall,
            capped=0,
            encoded_audio=8,
            audio_tokens=9,
            mlx_peak_mib=memory,
            footprint_mib=memory,
        )
        for end, partial, wall, lag, memory in [(200, 0, 180, 205, 12), (220, 1, 300, 400, 20)]
    ]
    cost = cost_summary(steps, {"A": 220}, 4)
    assert cost["late"] == cost["full_steps"] == 1
    assert cost["p95_ms"] == 180 and cost["max_queue_ms"] == 25
    assert cost["mlx_peak_mib"] == 20 and cost["rtf"] == 2.2


def test_display_cleanup_does_not_change_rollback_prompt():
    model = ScriptedModel(["哈" * 22, "好了"])
    stream = CumulativeStream(model, unfixed=0)
    rows = stream.feed(np.zeros(64000))
    assert rows[0].text == "哈" and model.prefills[1] == "哈" * 17


def test_number_diagnostic_preserves_primary_cer():
    from benchmarks.compare import normalize
    from benchmarks.score_strategy import spoken_numbers

    digits = "２００７ 年，400 只、3 万，1966年"
    words = "二零零七年，四百只、三万，一九六六年"
    assert spoken_numbers(digits) == spoken_numbers(words)
    assert normalize(digits) != normalize(words)


def test_stability_counts_retractions_even_if_final_text_matches():
    from benchmarks.score_strategy import stability

    def sequence(words):
        return [
            dict(
                text=word,
                stable=word if i == 3 else "",
                segment=0,
                ready_ms=i * 200 + 50,
                end_ms=i * 200,
                packet_ms=i * 200,
                final=i == 3,
            )
            for i, word in enumerate(words, 1)
        ]

    first = sequence(["同", "同音", "同音字"])
    next_run = sequence(["童", "同音", "同音字"])
    stats = stability(first, next_run)
    assert stats["changed"] == 1 and stats["changed_stable"] == 0
    assert stats["verified"] == {"retractions": 1, "removed": 1}
    assert stats["identical_final"] and stats["edits"] == 0
    next_run[1]["end_ms"] = 480
    with pytest.raises(ValueError, match="schedules"):
        stability(first, next_run)


def test_review_comparison_separates_settling_from_confirming():
    from benchmarks.score_strategy import initials, paired

    events = [
        dict(end_ms=200, ready_ms=261, text="好", stable="", final=False),
        dict(end_ms=400, ready_ms=445, text="好啊", stable="", final=False),
        dict(end_ms=1000, ready_ms=1152, text="好啊", stable="好啊", final=True),
    ]
    points, _, _ = initials(events, [("one", 50, "好啊")], "a", "beam2", True)
    stats = paired(points, ["beam2"])["beam2"]
    assert stats["correct_p50_ms"] == stats["settled_p50_ms"] == 211
    assert stats["confirmed_p50_ms"] == 1102


def test_review_step_breakdown_counts_queued_searches_and_excludes_tail():
    from benchmarks.score_strategy import review_counters, review_summary
    from benchmarks.strategy import settings

    cfg = settings("beam4")
    assert cfg["chunk_ms"] == 200 and cfg["commit_ms"] == 1000
    assert cfg["draft_tokens"] == 8 and cfg["beam_size"] == 4
    steps = []
    for end, elapsed, lag, searched in [(200, 64, 65, 0), (1000, 184, 215, 1), (1040, 80, 255, 1)]:
        row = dict(
            end_ms=end,
            final=end == 1040,
            stats=dict(
                compute_ms=elapsed,
                beam_searched=searched,
                beam_ms=45 * searched,
                extra_rollback=3 if end == 1000 else 0,
            ),
        )
        steps.append(
            dict(
                wall_ms=elapsed,
                lag_ms=lag,
                chunk_ms=200,
                partial=end % 200 != 0,
                **review_counters(row, cfg),
            )
        )
    info = review_summary(steps)
    assert info["confirm"]["late"] == info["searched"]["late"] == 1
    assert info["preview"]["p95_ms"] == 64 and info["searched"]["p95_ms"] == 184
    assert info["holds"] == 1 and info["extra_tokens"] == 3
    assert info["search_p50_ms"] == 45 and info["tail_searches"] == 1
    with pytest.raises(ValueError, match="scope"):
        review_counters(dict(row, final=False, end_ms=800), cfg)
    with pytest.raises(ValueError, match="scope"):
        review_counters(row, settings("adaptive"))


def test_fusion_experiment_only_changes_history_length_and_checks_its_age():
    from benchmarks.score_strategy import fusion_counters
    from benchmarks.strategy import FUSIONS, settings

    for rounds, policy in enumerate(FUSIONS, 3):
        config = settings(policy)
        assert config == dict(settings("draft200"), fusion_rounds=rounds)
        info = dict(rounds=rounds, rows=6, matched=1, proposed=True, changed=True, compute_ms=9)
        stats = dict(
            extra_rollback=0,
            beam_searched=False,
            fusion=info,
            generated_tokens=6,
            limit_hit=False,
            compute_ms=90,
        )
        row = dict(end_ms=2000, final=False, stats=stats)
        assert fusion_counters(row, config, 9)["replaced"] == 1
        with pytest.raises(ValueError, match="history"):
            fusion_counters(row, config, 0)
        with pytest.raises(ValueError, match="confirmation"):
            fusion_counters(dict(row, end_ms=1800), config, 8)
        with pytest.raises(ValueError, match="fixed"):
            fusion_counters(dict(row, stats=dict(stats, extra_rollback=1)), config, 8)
