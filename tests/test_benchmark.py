from dataclasses import replace

import numpy as np

from benchmarks.compare import accuracy, occurrences, summarize
from benchmarks.prepare_bilibili import manuscript
from benchmarks.score_manuscript import spoken
from benchmarks.score_pauses import pauses
from qwen_asr_streamkit.rescore import Revision
from qwen_asr_streamkit.stream import Event, Stats


def test_unlabeled_audio_has_no_cer_and_no_reference_terms():
    assert accuracy(None, "新文本") is None
    assert occurrences(None, ["地名"]) is None
    assert occurrences("ＡI，ai，火车站。", ["AI", "地名"]) == {"AI": 2, "地名": 0}


def test_extract_only_speech_and_convert_manuscript_cardinals():
    doc = "<p>标题</p><p class='t'>尊敬的各位，</p><p>增长<b>30%</b>。</p><p>谢谢！</p><p>页脚</p>"
    assert manuscript(doc) == "尊敬的各位，\n增长30%。\n谢谢！"
    assert spoken("８０，51，193，4，600，20%，5%，30%，50") == (
        "八十,五十一,一百九十三,四,六百,百分之二十,百分之五,百分之三十,五十"
    )
    assert spoken("2025，10，101，0") == "2025,十,一百零一,零"


def test_endpoint_timing_is_counted_once_for_whole_and_partial_last_chunks():
    stats = Stats(0, 1, 0, 2, False, 120, 0, 0, 0, 0, 20, 50, 0, 0, 0)
    step = Event(0, 1000, "你好", "", False, stats, (1, 2))
    end = replace(step, final=True, stats=None, revision=Revision(2, True, 2, 20))
    metrics, _, _ = summarize([step, end], None, None)
    assert metrics["rtf"] == 0.14
    assert metrics["cer"] is None and metrics["han"] is None and metrics["final_chars"] == 2
    assert metrics["revised_endpoints"] == 1
    metrics, _, _ = summarize([replace(end, stats=stats)], "你好", None)
    assert metrics["rtf"] == 0.12
    assert metrics["rescore_ms"] == 20


def test_pause_detection_retains_all_audio_and_fires_once_per_silence():
    voiced = np.full(48000, 9000, dtype=np.int16)
    silence = np.zeros(16000, dtype=np.int16)
    audio = np.concatenate([voiced, silence, voiced, silence[:7999], voiced])
    cuts = list(pauses(audio))
    assert cuts == [(0, 56000), (56000, len(audio))]
    assert np.array_equal(np.concatenate([audio[a:b] for a, b in cuts]), audio)
    assert list(pauses(np.zeros(160000, dtype=np.int16))) == [(0, 160000)]


def test_independent_packet_clock_keeps_backlog_after_slow_model():
    from benchmarks.realtime import play

    class Timer:
        now = 0

        def wait(self, duration):
            self.now += duration

        def feed(self, pkt):
            self.wait(0.032)
            return [len(pkt)]

        def finish(self):
            return []

    timer = Timer()
    observations = play(timer, np.zeros(960), clock=lambda: timer.now, wait=timer.wait)
    np.testing.assert_allclose([t[1] for t in observations], [0.02, 0.04, 0.06])
    np.testing.assert_allclose([t[2] for t in observations], [0.02, 0.052, 0.084])
    np.testing.assert_allclose([t[3] for t in observations], [0.052, 0.084, 0.116])


def test_timing_rejects_pre_speech_filler_and_accounts_for_revisions_and_handoff():
    from benchmarks.score_realtime import timeline

    updates = [
        ("嗯", "", False),
        ("花", "", False),
        ("华为", "", False),
        ("话", "", False),
        ("华为", "华", False),
        ("华", "华", True),
        ("为", "为", True),
    ]
    rows = [
        dict(text=t, stable=s, final=f, ready_ms=i * 200 + 40, end_ms=i * 200)
        for i, (t, s, f) in enumerate(updates, 1)
    ]
    transcript, early, events = timeline(rows, 300)
    assert early and transcript == "华为"
    assert events.tolist() == [[440, 1040, 1040], [640, 1440, 1440]]


def test_vad_bounds_require_a_run_and_discard_single_spikes():
    from benchmarks.mark_speech import bounds

    assert bounds([0.9, 0.1, 0.75, 0.6, 0.7, 0.1, 0.9]) == (64, 160)


def test_commit_scoring_checks_the_run_and_ignores_previews(tmp_path):
    import json
    from dataclasses import asdict

    import pytest

    from benchmarks.score_commit import evaluate, read
    from qwen_asr_streamkit import StreamConfig

    base = StreamConfig(chunk_ms=500, window_chunks=8, segment_ms=24000, overlap_ms=8000)

    def trace(tag, config, text):
        path = tmp_path / f"{tag}.json"
        rows = [
            dict(
                end_ms=500,
                text="盖",
                stable="",
                final=False,
                stats={"limit_hit": False, "replayed_audio": 0},
            ),
            dict(end_ms=1000, text=text, stable=text, final=True, stats=None),
        ]
        log = dict(config=asdict(config), model="mlx/metal/int8", rows=rows)
        path.write_text(json.dumps(log))
        return path

    traces = {
        "base500": trace("fast", base, "盖项目。"),
        "base1000": trace("slow", replace(base, chunk_ms=1000, window_chunks=4), "该项目"),
        "split500": trace("split", replace(base, commit_ms=1000), "该项目。"),
    }
    rows, _ = evaluate("demo", "该 项 目", traces)
    assert [r["errors"] for r in rows] == [1, 0, 0]
    assert rows[-1]["edits_vs_1000"] == 0 and rows[-1]["first_commit_audio_ms"] == 1000
    with pytest.raises(ValueError, match="Unexpected experiment"):
        read(traces["base500"], "split500")


def test_onset_scoring_uses_aligned_initials_and_rejects_guesses_before_voice():
    from benchmarks.score_preview import measure_onsets
    from benchmarks.score_realtime import summarize_one

    events = [
        ("甲", "", False),
        ("甲戊乙二", "甲", False),
        ("甲戊乙二丁", "甲戊乙二", False),
        ("甲戊乙二丁", "甲戊乙二丁", True),
    ]
    log = dict(
        config={"chunk_ms": 200},
        paced=True,
        rows=[
            dict(
                text=t,
                stable=s,
                final=f,
                end_ms=i * 200,
                packet_ms=i * 200,
                ready_ms=i * 200 + 75,
                stats=None,
            )
            for i, (t, s, f) in enumerate(events, 1)
        ],
    )
    parts = [("a", 215, "甲"), ("b", 350, "乙二"), ("c", 500, "丙"), ("d", 590, "丁")]
    _, _, chars = summarize_one("test", log, "甲乙二丙丁", None)
    rows = measure_onsets("test", parts, "甲戊乙二丁", chars, log["rows"])
    assert [r["status"] for r in rows] == ["before_voice", "matched", "mismatch", "matched"]
    assert rows[1]["first_settled_ms"] == 125
    assert rows[1]["first_confirmed_ms"] == 325


def test_preview_deadlines_skip_partial_tail_and_measure_consecutive_misses():
    from benchmarks.score_preview import deadlines

    updates = [
        dict(
            chunk=200,
            partial_chunk=int(i == 6),
            end_ms=i * 200,
            lag_ms=lag,
            queue_ms=0,
            replayed=104 if i == 3 else 0,
        )
        for i, lag in enumerate([100, 235, 243, 200, 210, 251], 1)
    ]
    stats = deadlines(updates)
    assert (stats["late"], stats["updates"], stats["max_consecutive_late"]) == (3, 5, 2)
    assert stats["replay_late"] == 1 and stats["gap_max_ms"] == 335


def test_preview_clock_verifies_uncommitted_updates_and_rejects_unpaced_runs():
    import pytest

    from benchmarks.score_preview import validate_clock

    rows = [
        dict(
            end_ms=i,
            sent_ms=i,
            packet_ms=i,
            ready_ms=i + 70,
            final=False,
            stable="",
            stats={"limit_hit": False},
        )
        for i in range(200, 1200, 200)
    ]
    rows[-1]["stable"] = "甲"
    log = dict(paced=True, config={"chunk_ms": 200, "commit_ms": 1000}, rows=rows)
    validate_clock(log, 1000)
    with pytest.raises(ValueError, match="paced"):
        validate_clock(dict(log, paced=False), 1000)
    with pytest.raises(ValueError, match="Missing"):
        validate_clock(dict(log, rows=rows[1:]), 1000)
    rows[2]["stable"] = "乙"
    with pytest.raises(ValueError, match="Preview"):
        validate_clock(log, 1000)


def test_demo_preserves_real_update_times_and_retracts_only_the_preview_at_rollover():
    from benchmarks.render_demo import displays

    config = dict(
        chunk_ms=200,
        commit_ms=1000,
        window_chunks=20,
        segment_ms=24000,
        overlap_ms=8000,
        eviction="fixed",
    )
    rows = [
        dict(
            ready_ms=24210,
            end_ms=24000,
            text="好旧",
            stable="好",
            final=False,
            stats={"limit_hit": False},
            handoff=None,
        ),
        dict(
            ready_ms=24211,
            end_ms=24000,
            text="好",
            stable="好",
            final=True,
            stats=None,
            handoff={"retained_windows": 2},
        ),
        dict(
            ready_ms=24300,
            end_ms=24200,
            text="新",
            stable="新",
            final=True,
            stats={"limit_hit": False},
            handoff=None,
        ),
    ]
    empty, preview, handoff, final = displays(dict(config=config, rows=rows, paced=True))
    assert not empty.stable and not empty.preview
    assert (preview.ready, preview.stable, preview.preview, preview.lag) == (24210, "好", "旧", 210)
    assert handoff.shift == 1 and not handoff.preview and not handoff.done
    assert final.stable == "好新" and final.late == 1 and final.done
