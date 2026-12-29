from benchmarks.compare import accuracy, distance, normalize
from qwen_asr_streamkit.handoff import Boundaries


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
    import numpy as np

    from qwen_asr_streamkit.handoff import select_suffix

    for scores in [np.zeros((3, 6, 12)), np.eye(12)[None, ::-1, :], np.full((3, 6, 12), np.nan)]:
        keep, _, why = select_suffix(scores, [4, 4], 0.9)
        assert keep == 2 and why != "coverage"
    # Attention falls entirely outside of the candidate suffix.
    weights = np.eye(32)[None, :16, :]
    assert select_suffix(weights, [4, 4], 0.9)[2] == "outside_budget"


def test_attention_mass_is_relative_to_available_history_and_never_keeps_holes():
    import numpy as np

    from qwen_asr_streamkit.handoff import select_suffix

    x = np.zeros((2, 20, 20))
    x[0, :, 0] = 1
    x[1, :14, :14] = np.eye(14)
    x[1, -6:, 12] = 0.12
    x[1, -6:, 19] = 0.88
    assert select_suffix(x, [4, 4], 0.90)[0] == 2
    assert select_suffix(x, [4, 4], 0.85)[0] == 1
