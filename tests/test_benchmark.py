import hashlib
import json
import wave
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.compare import accuracy, occurrences, summarize
from benchmarks.prepare_bilibili import manuscript
from benchmarks.prepare_tts_questions import RATE, SCRIPT, assemble
from benchmarks.score_manuscript import spoken
from benchmarks.score_pauses import pauses
from benchmarks.score_speakers import exact_phrases
from benchmarks.score_tts import (
    busy_seconds,
    coverage,
    overlaps_mt,
    playback,
    playback_stop,
    question_handoffs,
    queue_stats,
    score,
    stats,
    switch_delays,
    validate_rounds,
    verify_input,
)
from benchmarks.score_tts_questions import body_timings, question_rows
from benchmarks.score_tts_series import audio_clock, handovers, pooled_scores
from voxstreamkit.rescore import Revision
from voxstreamkit.stream import Event, Stats


def test_natural_switch_preserves_all_earlier_pcm_until_a_hard_reset():
    switches = [dict(at=100, keepQueue=True), dict(at=210, keepQueue=True)]
    assert playback_stop(switches, 50, 4) == float("inf")
    assert playback_stop(switches + [dict(at=300)], 50, 4) == 300


def test_demo_checks_the_same_samples_sent_over_the_wire(tmp_path):
    pcm = np.array([-32768, -1, 0, 1, 32767], dtype="<i2").tobytes()
    run = {"inputPcm": {"sha256": hashlib.sha256(pcm).hexdigest(), "samples": 5}}
    path = tmp_path / "source.wav"

    def write(samples, rate=16000):
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", "NONE"))
            output.writeframes(samples)

    write(pcm)
    verify_input(path, run)
    with pytest.raises(ValueError, match="measured"):
        verify_input(path, {})
    write(pcm[:-1] + b"\x00")
    with pytest.raises(ValueError, match="measured"):
        verify_input(path, run)
    write(pcm, rate=24000)
    with pytest.raises(ValueError, match="16 kHz"):
        verify_input(path, run)


def test_question_replay_spreads_whole_pairs_between_language_switches():
    groups = [
        [(text, b"\x10\x01" * 100) for text in block.splitlines()]
        for block in SCRIPT.read_text().strip().split("\n\n")
    ]
    data, entries = assemble(groups)
    assert len(data) == 180 * RATE * 2
    assert len(entries) == 24
    assert [row["start_ms"] for row in entries[::8]] == [250, 60250, 120250]
    assert [row["end_ms"] for row in entries[7::8]] == [57000, 117000, 177000]
    for row in entries:
        statement, question = row["text"].split("。")
        assert len(statement) >= 18 and question.endswith("？")
        offset = round(row["start_ms"] * RATE / 1000) * 2
        assert data[offset : offset + 200] == b"\x10\x01" * 100


def test_script_questions_keep_merged_interrupted_and_unobserved_cases_distinct():
    phrases = ["甲，", "谁？", "乙，哪？", "丙。", "何时？", "丁。", "哪儿？"]
    manifest = [
        dict(id=i, text=s)
        for i, s in enumerate(["甲。谁？", "乙。哪？", "丙。何时？", "丁。哪儿？"])
    ]
    commits, speech = [], []
    start = 0
    for text in phrases:
        end = start + len(text)
        commits.append(dict(start=start, end=end, text=text))
        speech.append(
            dict(
                source_start=start,
                source_end=end,
                confirmed_to_play_ms=100,
                started_playback=1,
                played_fully=1,
            )
        )
        start = end
    speech[1]["played_fully"] = 0
    speech[-3]["started_playback"] = 0
    speech[-1]["confirmed_to_play_ms"] = ""
    run = dict(final="".join(phrases), commits=commits)
    rows = list(question_rows(manifest, run, speech))
    assert [r["status"] for r in rows] == [
        "interrupted",
        "not_separate",
        "not_started",
        "no_round_timestamp",
    ]
    assert [r["confirmed_to_play_ms"] for r in rows] == [100, "", "", ""]
    with pytest.raises(ValueError, match="differs"):
        list(question_rows(manifest, run | {"final": "原文变了"}, speech))


def test_body_timing_ignores_late_punctuation_not_unconfirmed_or_cancelled_text():
    run = dict(
        start=1000,
        final="🎤好。谁？",
        rounds=[
            dict(at=1090, stable="🎤错"),
            dict(at=1120, stable="🎤好"),
            dict(at=1190, stable="🎤好。"),
        ],
    )
    row = dict(source_start=0, source_end=4, started_playback="1", commit_ms="200", play_ms="40")
    first, moved, unknown, stopped = body_timings(
        run,
        [
            row,
            row | dict(source_end=3),
            row | dict(source_start=4, source_end=6),
            row | dict(started_playback="0"),
        ],
    )
    assert first["body_end"] == moved["body_end"] == 3
    assert first["body_to_play_ms"] == moved["body_to_play_ms"] == 120
    assert unknown["body_to_play_ms"] == stopped["body_to_play_ms"] == ""


def test_question_wait_is_split_at_the_end_of_the_previous_audio():
    source = "🟩" + "字" * 16 + "。为什么？"
    leader = dict(
        source_start=0, source_end=19, language="ja", scheduled_end_ms=4400, played_fully=1
    )
    question = dict(
        source_start=19,
        source_end=23,
        language="ja",
        commit_ms=2400,
        play_ms=2050,
        confirmed_to_play_ms=2250,
    )
    (result,) = question_handoffs(source, [leader, question])
    assert result["previous_audio_remaining_ms"] == 2200
    assert result["extra_wait_ms"] == 50
    (early,) = question_handoffs(
        source, [leader | {"source_end": 18}, question | {"source_start": 18}]
    )
    assert early == result | {"source_start": 18}
    assert not question_handoffs(source, [leader, question | {"language": "en"}])
    assert not question_handoffs(source, [leader | {"played_fully": 0}, question])


def test_speech_rtf_counts_prefetch_once_and_excludes_idle():
    rows = [
        {"request_ms": 600, "elapsed_ms": 600},
        {"request_ms": 100, "elapsed_ms": 700},
        {"request_ms": 230, "elapsed_ms": 150},
        {"request_ms": 1800, "elapsed_ms": 300},
    ]
    assert busy_seconds(rows) == 1.4


def test_prefetch_preserves_transport_and_confirmed_playback_timings(tmp_path):
    span = {"start": 0, "end": 2, "language": "en", "committed": 410}
    block = {"frames": 800, "channels": 1, "rate": 10000, "at": 410, "lead": 20, "warm": True}
    run = {
        "start": 100,
        "epoch": 0,
        "onset": 120,
        "firstWord": 200,
        "rounds": [{"end": 200, "due": 300, "at": 360, "compute": 55, "stable": "好。"}],
        "final": "好。",
        "done": True,
        "errors": [],
        "packets": 10,
        "preparations": [span],
        "commits": [span],
        "blocks": [block],
        "switches": [],
        "mt": [],
        "mem": [{"t": 150, "rss": 1024}],
        "speech": [
            span | {"phase": phase, "at": 410} | data
            for phase, data in [
                ("queued", {}),
                ("start", {"receivedAt": 190}),
                ("first", {"receivedAt": 280}),
                ("end", {"receivedAt": 340, "seconds": 0.08}),
                ("scheduled", {"lead": 20}),
            ]
        ],
    }
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "server.log").write_text("")
    (tmp_path / "speech.pcm").write_bytes(np.full(800, 8000, dtype="<i2").tobytes())
    _, summary = score(tmp_path, reference="你 好！")
    assert summary["cer"] == {"chars": 2, "errors": 1, "cer": 50.0}
    assert json.loads((tmp_path / "summary.json").read_text())["cer"] == summary["cer"]
    tts = summary["tts"]
    assert tts["preparations_adopted"] == tts["warm_starts"] == 1
    assert tts["request_first_ms"]["p50"] == 90
    assert tts["pcm_ready_before_commit_ms"]["p50"] == 130
    assert tts["first_ms"]["p50"] == tts["admission_ms"]["p50"] == 0
    assert tts["play_ms"]["p50"] == 20
    assert tts["confirmed_to_play_ms"]["p95_nearest_rank"] == 70
    assert tts["confirmed_starts_over_2s"] == 0


def test_translation_overlap_handles_aborted_nested_and_abutting_requests():
    requests = [{"at": 13, "end": 17}, {"at": 10, "end": 40}, {"at": 50, "end": 55}]
    rounds = [{"due": t, "at": t + 10} for t in [0, 10, 20, 40, 50, 60]]
    assert list(overlaps_mt(rounds, requests)) == [0, 1, 1, 0, 1, 0]


def test_backlog_includes_unrequested_commits_and_stops_at_switch():
    rows = [
        {"commit_ms": 50, "wait_until_ms": 650, "request_ms": 500},
        {"commit_ms": 300, "wait_until_ms": 600},
    ]
    samples = queue_stats(rows, 800)
    assert [s["waiting"] for s in samples] == [0, 1, 2, 1, 0]
    assert [s["oldest_wait_ms"] for s in samples] == [0, 150, 350, 550, 0]


def test_small_replays_show_the_deadline_at_the_nearest_rank_as_well_as_interpolation():
    sample = stats([1500] * 55 + [2500, 2700, 3200])
    assert sample["p95"] == 1650
    assert sample["p95_nearest_rank"] == 2500
    assert stats([]) == {}


def test_speech_coverage_counts_missing_and_repeated_javascript_offsets():
    run = {"final": "甲😀乙", "commits": [{"start": 0, "end": 3}, {"start": 1, "end": 3}]}
    assert coverage(run) == {"source_units": 4, "uncommitted_units": 1, "repeated_units": 2}


def test_switch_first_packet_must_belong_to_this_generation():
    run = {
        "switches": [{"at": 100, "target": "ja"}, {"at": 200, "target": "en"}],
        "speech": [
            dict(phase="first", language="ja", committed=80, at=120),
            dict(phase="first", language="ja", committed=130, at=201),
            dict(phase="first", language="en", committed=220, at=250),
        ],
    }
    assert switch_delays(run) == [
        {"target": "ja", "first_ms": None},
        {"target": "en", "first_ms": 50},
    ]


def test_speech_timeline_flushes_scheduled_audio_on_language_change(tmp_path):
    block = {"frames": 800, "channels": 2, "rate": 10000}
    (tmp_path / "speech.pcm").write_bytes(np.full(4800, 8000, dtype="<i2").tobytes())
    result = playback(
        tmp_path,
        {
            "start": 500,
            "switches": [{"at": 600}],
            "blocks": [
                block | {"at": 530, "lead": 20},
                block | {"at": 550, "lead": 80},
                block | {"at": 650, "lead": 20},
            ],
            "rounds": [{"end": 200}],
        },
    )
    assert result["first_non_silent_ms"] == 50
    assert result["flushed_pcm_s"] == 0.11
    assert result["tail_ms"] == 50.0


def test_switch_retains_only_the_live_sentence_until_its_actual_end(tmp_path):
    block = dict(frames=800, channels=1, rate=10000)
    (tmp_path / "speech.pcm").write_bytes(np.full(3200, 9000, dtype="<i2").tobytes())
    result = playback(
        tmp_path,
        {
            "start": 500,
            "switches": [{"at": 600, "keep": 0}],
            "blocks": [
                block | dict(source=0, at=520, lead=30),
                block | dict(source=0, at=540, lead=90),
                block | dict(source=3, at=560, lead=150),
                block | dict(source=3, at=640, lead=70),
            ],
            "rounds": [{"end": 200}],
        },
    )
    assert result["flushed_pcm_s"] == 0.08
    assert result["opening_gaps_ms"]["n"] == 0
    assert result["tail_ms"] == 90


def test_voice_scoring_tracks_exact_pcm_and_rejects_incomplete_playout(tmp_path):
    pcm = np.array([10, 20, 30, 40, 50, 60], dtype="<i2")
    pcm.tofile(tmp_path / "speech.pcm")
    blocks = [
        dict(source=src, frames=2, channels=1, rate=48000, audioEnd=i / 24000, endedClock=1)
        for i, src in enumerate([0, 0, 8], 1)
    ]
    rows = [dict(played_fully="1", source_start=str(i), source_end=str(i + 8)) for i in (0, 8)]
    segments = exact_phrases(tmp_path, {"blocks": blocks}, rows)
    np.testing.assert_array_equal(segments[0], pcm[:4])
    np.testing.assert_array_equal(segments[8], pcm[4:])
    cancelled = dict(rows[1], played_fully="", unscheduled_s="3.4")
    replaced = [rows[0], cancelled, rows[1]]
    retry = exact_phrases(tmp_path, {"blocks": blocks}, replaced)
    np.testing.assert_array_equal(retry[8], pcm[4:])
    cancelled["play_ms"] = "0"
    with pytest.raises(ValueError, match="partial"):
        exact_phrases(tmp_path, {"blocks": blocks}, replaced)
    rows[1]["played_fully"] = "0"
    with pytest.raises(ValueError, match="partial"):
        exact_phrases(tmp_path, {"blocks": blocks}, rows)
    del blocks[0]["endedClock"]
    with pytest.raises(ValueError, match="clock"):
        exact_phrases(tmp_path, {"blocks": blocks}, rows)


def test_audio_clock_does_not_charge_callback_delay_or_sentence_breaks_as_gaps():
    def block(start, end, callback):
        return dict(source=start, audioEnd=end, frames=800, rate=10000, endedClock=callback)

    values = audio_clock(
        [
            block(0, 1.0, 1.5),
            block(0, 1.08, 1.51),
            block(0, 1.42, 1.43),
            block(1, 2.5, 2.51),
            block(1, 2.58, 2.54),
        ]
    )
    assert values["largest_gap_ms"] == 260
    assert values["gaps"] == values["opening_gaps"] == values["early_ended"] == 1
    assert values["missing_ended"] == 0
    assert values["scheduled_overlaps"] == 0
    overlap = audio_clock([block(0, 1.0, 1.0), block(3, 1.07, 1.07)])
    assert overlap["scheduled_overlaps"] == 1


def test_switch_reports_both_the_remaining_audio_and_the_new_confirmed_wait():
    run = {"start": 500, "switches": [{"at": 1500, "end": 1000, "keep": 0, "target": "en"}]}
    old = dict(
        language="ja", source_start=0, commit_ms=700, scheduled_end_ms=1700, played_fully="1"
    )
    new = dict(
        language="en",
        source_start=5,
        commit_ms=1200,
        play_ms=500,
        started_playback="1",
        confirmed_to_play_ms=600,
    )
    (event,) = handovers(run, [old, new])
    assert event["remaining_ms"] == event["new_start_ms"] == 700
    assert event["new_confirmed_to_play_ms"] == 600
    assert event["retained_complete"] == 1


def test_series_pools_samples_without_averaging_percentiles_or_imputing_missing_times(tmp_path):
    folders = [tmp_path / "switch-1", tmp_path / "en-1"]
    for folder, times in zip(folders, [[100] * 19, [2100]], strict=True):
        folder.mkdir()
        (folder / "body_timings.csv").write_text(
            "confirmed_to_play_ms,body_to_play_ms\n"
            + "".join(f"{v},{v + 50}\n" for v in times)
            + ",\n"
        )
        (folder / "original_questions.csv").write_text("confirmed_to_play_ms\n1200\n")
        (folder / "rounds.csv").write_text("return_ms\n200\n201\n")
        (folder / "speech.csv").write_text(
            "status,request_first_ms,rtf\ndone,100,0.35\ncancelled,140,\ncancelled,,\n"
        )
    scores = pooled_scores(folders)
    assert scores["confirmed_to_play_ms"]["n"] == 20
    assert scores["confirmed_to_play_ms"]["p95_nearest_rank"] == 100
    assert scores["body_to_play_ms"]["p95_nearest_rank"] == 150
    assert scores["over_2s"] == 1
    assert scores["asr_return_ms"]["n"] == 4
    assert scores["over_200_ms"] == 2
    assert scores["timeout_pct"] == 50
    assert scores["tts_request_first_ms"]["n"] == 4
    assert scores["tts_request_first_ms"]["p50"] == 120
    assert scores["tts_rtf"]["n"] == 2
    assert scores["tts_rtf"]["p95"] == 0.35


def test_real_series_uses_a_reference_without_question_boundaries(tmp_path, monkeypatch):
    import sys

    from benchmarks import score_tts_series as series

    ref = tmp_path / "ref.txt"
    ref.write_text("真实的连续讲话", encoding="utf-8")
    wav = tmp_path / "sample.wav"
    recorded = []

    def evaluate(folder, manifest, *, reference, source):
        assert manifest is None
        assert reference == "真实的连续讲话" and source == wav
        recorded.append(folder.name)
        return dict(run=folder.name, confirmed_p95_ms=1600, asr_p95_ms=95, timeouts=0), []

    monkeypatch.setattr(series, "evaluate", evaluate)
    monkeypatch.setattr(series, "pooled_scores", lambda folders: {"runs": len(folders)})
    monkeypatch.setattr(
        sys,
        "argv",
        ["score", str(tmp_path), "--runs", "3", "--reference", str(ref), "--source", str(wav)],
    )
    series.main()
    assert recorded == ["switch-1", "switch-2", "switch-3"]
    assert json.loads((tmp_path / "pooled.json").read_text()) == {"all": {"runs": 3}}


def test_tts_finish_can_promote_a_preview_at_the_same_audio_offset():
    last = dict(final=True, stable="最后一句", preview="")
    run = dict(packets=20, final="最后一句", rounds=[{}, {}, last])
    rows = [dict(end_ms=t, phase="preview") for t in (200, 400, 400)]
    validate_rounds(run, rows)
    assert [r["phase"] for r in rows] == ["preview", "preview", "final"]
    last["final"] = False
    with pytest.raises(AssertionError):
        validate_rounds(run, rows)
    last["final"] = True
    with pytest.raises(AssertionError):
        validate_rounds(run, [rows[0], rows[0], rows[2]])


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
    from voxstreamkit import StreamConfig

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
