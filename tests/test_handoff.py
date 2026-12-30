import numpy as np

from benchmarks.alignment import measure
from benchmarks.compare import accuracy, distance, normalize
from qwen_asr_streamkit.handoff import Boundaries, _monotone, align_text, select_suffix


def test_provisional_punctuation_and_partial_utf8_do_not_shift_the_split():
    edges = Boundaries(keep_windows=1)
    edges.record("今天。")
    edges.record("今天我们")
    ids = tuple("今天，明天".encode())
    cut = edges.trim(ids, lambda x: bytes(x).decode(errors="replace"), 0)
    assert bytes(ids[cut:]).decode() == "明天"


def test_discard_marker_not_based_on_chars_per_second():
    edges = Boundaries(keep_windows=2)
    for text in ["天", "天气晴朗", "天气晴朗，我们出发"]:
        edges.record(text)
    vocab = ["天", "气", "晴朗", "，", "我们", "出发"]

    def decode(ids):
        return "".join(vocab[i] for i in ids)

    stable = tuple(range(len(vocab)))
    cut = edges.trim(stable, decode, 0)
    assert cut == 1
    edges.record("气晴朗，我们出发了")
    assert edges.trim(stable[cut:], decode, 0) == 3


def test_cer_counts_chinese_latin_numbers_and_punctuation_separately():
    assert normalize("A，３号。") == "a3号"
    assert distance("今天下雨", "明天下大雨") == 2
    assert accuracy("A，３号。", "B三号")["errors"] == 2
    assert accuracy("A，３号。", "B三号", han=True)["errors"] == 1


def test_attention_sinks_backward_heads_and_nonfinite_data_fall_back_to_full_budget():
    for scores in [np.zeros((3, 6, 12)), np.eye(12)[None, ::-1, :], np.full((3, 6, 12), np.nan)]:
        keep, _, why = select_suffix(scores, [4, 4], 0.9)
        assert keep == 2 and why != "coverage"
    # Attention falls entirely outside of the candidate suffix.
    weights = np.eye(32)[None, :16, :]
    assert select_suffix(weights, [4, 4], 0.9)[2] == "outside_budget"


def test_attention_mass_is_relative_to_available_history_and_never_keeps_holes():
    x = np.zeros((2, 20, 20))
    x[0, :, 0] = 1
    x[1, :14, :14] = np.eye(14)
    x[1, -6:, 12] = 0.12
    x[1, -6:, 19] = 0.88
    assert select_suffix(x, [4, 4], 0.90)[0] == 2
    assert select_suffix(x, [4, 4], 0.85)[0] == 1


def alignment(weights, **changes):
    args = dict(
        audio_cut=4,
        query_end=8,
        lexical_cut=5,
        stable=tuple(b"abcdefgh"),
        hidden=0,
        decode=lambda ids: bytes(ids).decode(errors="replace"),
    )
    return align_text(weights, **(args | changes))


def test_monotone_alignment_handles_reversals_and_absolute_query_positions():
    fitted = _monotone(np.array([0, 0.8, 0.4, 1]), np.array([1, 1, 3, 1]))
    np.testing.assert_allclose(fitted, [0, 0.5, 0.5, 1])
    tracks = np.stack([np.eye(8)] * 4)
    # Two heads look ahead by two tokens. A tie cannot move the boundary early.
    tracks[:2, 2:4] = np.eye(8)[4:6]
    result = alignment(tracks, query_end=10, stable=tuple(b"0123456789"))
    assert result.reason == "attention" and result.cut == 6


def test_straddling_tokens_unicode_and_punctuation_are_kept_whole():
    tracks = np.stack([np.eye(8)] * 2)
    tracks[:, 3, 3:5] = [0.65, 0.35]
    assert alignment(tracks).cut == 3
    tracks[:, 3, 3:5] = [1, 0]
    assert alignment(tracks, stable=tuple("abc天ef".encode())).cut == 3
    assert alignment(tracks, stable=tuple(b"abcd.efg")).cut == 5


def test_unreliable_or_unsafe_text_alignment_falls_back_to_checkpoint():
    tracks = np.stack([np.eye(8)] * 2)
    for weights, changes, reason in [
        (tracks[:, :5], {}, "insufficient_evidence"),
        (tracks * np.nan, {}, "insufficient_evidence"),
        (tracks[:1], {}, "no_consensus"),
        (tracks, {"query_end": 20}, "outside_probe"),
        (tracks, {"hidden": 5}, "outside_stable"),
        (tracks, {"stable": tuple(b"abc"), "lexical_cut": 3}, "outside_stable"),
        (tracks, {"audio_cut": 1}, "large_shift"),
        (np.pad(tracks, ((0, 0), (0, 0), (4, 0))), {}, "unbracketed"),
    ]:
        result = alignment(weights, **changes)
        assert result.cut == result.lexical_cut and result.reason == reason


def test_ambiguous_attention_across_a_pause_uses_lexical_boundary():
    tracks = np.zeros((3, 8, 64))
    tracks[:, np.arange(8), [0, 2, 4, 6, 54, 56, 58, 60]] = 1
    tracks[0, 4, [54, 7]] = [0, 1]
    assert alignment(tracks, audio_cut=32).reason == "ambiguous_pause"


def test_next_checkpoint_is_rebased_by_actual_removed_characters():
    edges = Boundaries(2)
    for text in ("abcde", "abcdef", "abcdefgh"):
        edges.record(text)
    ids = tuple(b"abcdefgh")

    def decode(tokens):
        return bytes(tokens).decode()

    result = alignment(np.stack([np.eye(8)] * 2))
    assert edges.estimate(ids, decode, 0) == 5
    assert edges.trim(ids, decode, 0, alignment=result) == 4
    edges.record("efghij")
    assert edges.estimate(tuple(b"efghij"), decode, 0) == 2


def test_paired_seam_metrics_distinguish_insertions_from_repetition():
    ref = "甲乙丙丁戊"
    first = [dict(text="甲乙丙", final=True), dict(text="乙丙丁戊", final=True)]
    second = [dict(text="甲乙", final=True), dict(text="丙新丁戊", final=True)]
    base, covered = measure(first, ref, None)
    trial, reused = measure(second, ref, covered)
    assert reused is covered
    assert (base["I"], base["repeats"]) == (2, 1)
    assert (trial["I"], trial["repeats"]) == (1, 0)
