import pytest

from benchmarks.native_report import split_sessions, summarize, timing


def sample():
    stamp = {"end_ms": 200, "segment": 0}
    mt = {**stamp, "text": "Hello", "source": "你好。"}
    return [
        {
            **stamp,
            "type": "partial",
            "at_ms": 401,
            "compute_ms": 80,
            "round_ms": 201,
            "text": "你好",
        },
        {**stamp, "type": "final", "at_ms": 402, "text": "你好。", "handoff": True},
        {**mt, "type": "translation", "at_ms": 418, "since_final_ms": 16, "repaired": True},
        {**mt, "type": "first_audio", "at_ms": 500, "since_final_ms": 98},
        {**stamp, "type": "simulated_playback", "at_ms": 555, "since_final_ms": 153},
        {
            "type": "done",
            "finals": 1,
            "synthesized_frames": 4800,
            "rendered_frames": 4800,
            "input_ms": 200,
            "elapsed_ms": 655,
        },
    ]


def test_native_report_timing():
    assert timing([]) is None
    assert timing(range(12))["p95"] == 11
    assert timing(range(20))["p95"] == 18
    report = summarize(sample(), "你好")
    assert report["asr_round_ms"]["n"] == report["over_200_ms"] == 1
    assert report["confirmed_to_simulated_start_ms"]["p95"] == 153
    assert report["translation_to_pcm_ms"]["p95"] == 82
    assert report["pcm_to_simulated_start_ms"]["p95"] == 55
    assert report["repaired"] == report["handoffs"] == 1
    assert report["synthesis_ms"] == 100
    assert report["drain_ms"] == 455
    assert not report["asr_accuracy"]["errors"]


def test_native_report_rejects_partial_or_reordered_data():
    rows = sample()
    with pytest.raises(ValueError, match="complete"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="order"):
        summarize(rows[:3] + rows[4:])
    rows[-1]["rendered_frames"] -= 1
    with pytest.raises(ValueError, match="frame mismatch"):
        summarize(rows)
    rows[2]["source"] = "好。"
    with pytest.raises(ValueError, match="source differs"):
        summarize(rows)


def test_recording_boundaries():
    rows = sample()
    next_file = [dict(r, input_index=1) for r in rows]
    assert split_sessions(rows + next_file) == [rows, next_file]
    with pytest.raises(ValueError, match="input index"):
        split_sessions(rows[:-1] + next_file)
    with pytest.raises(ValueError, match="Missing done"):
        split_sessions(rows + next_file[:-1])
