import json
from collections import Counter

import pytest

from benchmarks.score_soak import concurrency, quality, report, timing, turnover

pytest.importorskip("websockets.asyncio.client")
from benchmarks import m4_fusion
from benchmarks.gc_probe import extract
from benchmarks.m4_fusion import overlap_times
from benchmarks.score_adaptive import outliers, ring_stats, validate_trace
from benchmarks.score_alignment_soak import handoff_metrics, matched_rounds, schedule
from benchmarks.score_rollover_soak import paired_previews, preview_summary
from benchmarks.score_tail_soak import account, first_previews
from benchmarks.soak import RATE, plan, score, transport_times
from qwen_asr_streamkit.latency import RoundTiming


def test_gc_probe_uses_shared_clock_and_excludes_startup_and_teardown(tmp_path):
    (tmp_path / "service.log").write_text(
        "gc_pause 9.01 9.02 2\nINFO: ready\ngc_pause 12.5 12.503 1\ngc_pause 610 610.1 2\n"
    )
    extract(tmp_path, 10)
    assert json.loads((tmp_path / "gc_pauses.json").read_text()) == [
        {"start_ms": 2500, "duration_ms": 3.0, "generation": 1}
    ]


def test_shared_batch_latency_is_disjoint_and_reconciles_with_the_client_clock():
    trace = RoundTiming(1.002, 1.010, background=0.040, rebuild=0.020, rebuilt_tokens=52)
    trace.step(1.030, 1.095, 0.025, (0.990, 1.020), cpu=0.012, mixed=True)
    trace.step(1.100, 1.130, 0.010, None, cpu=0.003, mixed=True, long_mixed=True)
    event = dict(timing=trace.payload(2, 1.135), replayed_audio=0)
    extra = transport_times(event, 1, 1, 1.140)
    row = dict(
        **extra,
        session=0,
        lane=2,
        end_ms=24200,
        due_ms=24200,
        confirm=0,
        send_lag_ms=1,
        lag_ms=140,
    )
    assert account(row) == dict(queue_ms=48, response_ms=10, residual_ms=0)
    assert row["dispatch_in_kv_ms"] == 10 and row["background_kv_ms"] == 40
    assert row["kv_ms"] == 20 and row["peer_kv_ms"] == 15
    assert row["prefill_ms"] == 38 and row["decode_ms"] == 20
    assert row["worker_cpu_ms"] == 15
    assert row["mixed_steps"] == 1 and row["mixed_decode_ms"] == 20
    assert row["long_mixed_steps"] == 1 and row["long_mixed_decode_ms"] == 20
    assert validate_trace(row) == 0
    with pytest.raises(ValueError, match="Mixed continuation"):
        validate_trace(dict(row, mixed_decode_ms=21))
    with pytest.raises(ValueError, match="Invalid long prefill count"):
        validate_trace(dict(row, long_mixed_steps=2))
    with pytest.raises(ValueError, match="Long prefill exceeds"):
        validate_trace(dict(row, long_mixed_decode_ms=21))
    with pytest.raises(ValueError, match="Invalid continuation draft"):
        validate_trace(dict(row, retry_tokens=2, retry_accepted=3))
    handoff = dict(session=0, lane=2, ordinal=0, end_ms=24000, compute_ms=2, prepared_audio=104)
    samples = first_previews([handoff], [row])
    assert samples[2, 0, 24200]["background_tokens"] == 52
    with pytest.raises(ValueError, match="Missing retained"):
        first_previews([dict(handoff, prepared_audio=52)], [row])
    with pytest.raises(ValueError, match="Invalid round"):
        account(dict(row, lag_ms=150))
    with pytest.raises(ValueError, match="common monotonic"):
        transport_times(event, 1, 1, 0.4)
    assert transport_times({}, 1, 1, 2) == {}


def test_ring_threshold_uses_unrounded_latency_counts():
    initial = dict(
        m4_ring=True,
        m4_ring_tiled=3,
        m4_ring_wrapped=0,
        m4_ring_grows=0,
        protected_decode_steps=0,
        priority_steps=0,
        long_mixed_batches=0,
        mixed_prefill_decode_batches=0,
    )
    run = dict(before=initial, after=dict(initial, m4_ring_tiled=5, m4_ring_wrapped=1))
    row = dict(mixed_steps=0, long_mixed_steps=0, lag_ms=200)
    clock = dict.fromkeys(range(1000), row)
    clock[0] = dict(row, mixed_steps=1, long_mixed_steps=1, long_mixed_decode_ms=64, lag_ms=201)
    result = ring_stats(run, clock)
    assert result["within_target"] and result["long_mixed"]["late"] == 1
    assert result["counters"]["m4_ring_tiled"] == 2
    del clock[1]
    assert not ring_stats(run, clock)["within_target"]
    with pytest.raises(ValueError, match="circular attention"):
        ring_stats(dict(before=initial, after=initial), clock)


def test_deadline_audit_keeps_new_misses_and_unmatched_exits():
    trace = RoundTiming(0, 0)
    trace.step(0, 0.1, 0, None)
    event = dict(timing=trace.payload(0, 0.1), replayed_audio=0)

    def row(lag):
        return dict(
            **transport_times(event, 0, 0, lag / 1000),
            lag_ms=lag,
            send_lag_ms=0,
            due_ms=2400,
            confirm=0,
        )

    previous = {(0, 3, 200): row(201), (2, 1, 200): row(200), (3, 3, 400): row(218)}
    current = {(0, 3, 200): row(200), (2, 1, 200): row(213)}
    a, b, c = outliers(previous, current)
    assert a["previous_late"] and not a["current_late"]
    assert not b["previous_late"] and b["current_late"]
    assert c["previous_late"] and "current_lag_ms" not in c


def test_four_stream_verification_excludes_every_development_recording(monkeypatch):
    def samples(source):
        import numpy as np

        for i in range(16):
            yield (f"{source}-{i}", np.zeros(100, dtype="<i2"), "字")

    monkeypatch.setattr(m4_fusion, "clips", samples)
    data, names = m4_fusion.remaining_corpus()
    train = {f"{source}-{n + j}" for source, n in m4_fusion.DATA for j in range(3)}
    remaining = {item for lane in names for item in lane}
    assert len(remaining) == 36 and not remaining.intersection(train)
    assert len(data) == 4 and all(len(pcm) == 1800 and len(ref) == 9 for pcm, ref in data)


def test_four_stream_summary_counts_whole_chunks_and_local_confirmation_times():
    # Lanes start at 0, 333, 666 and 999 ms. Lane 0 stops at 2000 ms.
    run = dict(
        stagger_ms=333,
        updates=[
            dict(lane=0, end=1000, lag_ms=400),
            dict(lane=3, end=200, lag_ms=200),
            dict(lane=3, end=1000, lag_ms=201),
            dict(lane=0, end=2000, lag_ms=150),
            dict(lane=1, end=1800, lag_ms=500),
        ],
    )
    active = overlap_times([run], [2, 2, 2, 2])
    assert active["updates"] == 3 and active["late"] == 1
    assert active["preview"]["updates"] == 1 and active["preview"]["late"] == 0
    assert active["confirm"]["updates"] == 2 and active["confirm"]["late_pct"] == 50


def test_balanced_seeded_schedule_keeps_all_clips_and_cyclic_turnover():
    data = [(str(i), range(int(10.8 * RATE)), "") for i in range(48)]
    lanes = plan(data, 20261229)
    assert lanes == plan(data, 20261229)
    clips = Counter()
    assert len(lanes) == 4
    for delay, cases, bridge, tail in lanes:
        assert delay < 0.2 and bridge.until > 300 and tail.until == 600
        assert {"cancel", "disconnect", "finish"} == {c.mode for c in cases}
        clips.update(i for c in cases if c.mode == "finish" for i in c.ids)
        assert sum(c.seconds or len(c.ids) * 10.8 for c in cases) < bridge.until
    assert clips == Counter({i: 2 for i in range(48)})


def test_concurrency_excludes_reconnect_and_drain_times():
    sessions = [
        dict(lane=0, start_ms=0, stop_ms=500, closed_ms=600, mode="finish"),
        dict(lane=1, start_ms=0, stop_ms=1000, closed_ms=1050, mode="cancel"),
        dict(lane=0, start_ms=700, stop_ms=1000, closed_ms=1070, mode="finish"),
    ]
    occupied, gaps = concurrency(sessions, 1000)
    assert occupied == {"1": 0.2, "2": 0.8}
    assert gaps == [dict(start=700, gap=200, mode="finish")]
    sessions[2]["start_ms"] = 590
    with pytest.raises(ValueError, match="Two live sessions"):
        concurrency(sessions, 1000)


def test_paired_cer_counts_reference_characters_only_and_ignores_exits():
    sessions = [
        dict(session=i, lane=0, mode=mode, ok=True)
        for i, mode in enumerate(["finish", "cancel", "disconnect", "finish", "finish"])
    ]
    outputs = {0: ((1,), "你好", "你"), 3: ((1,), "你好", "你好"), 4: ((2,), "甲", "乙")}
    score(sessions, outputs)
    assert sessions[3]["paired_edits"] == 1
    assert "errors" not in sessions[1] and "errors" not in sessions[2]
    for row in sessions:
        if row["mode"] == "finish":
            row["chars"] = len(outputs[row["session"]][1])
    assert quality([s for s in sessions if s["mode"] == "finish"]) == dict(
        scored=3, chars=5, errors=2, cer_pct=40.0
    )
    assert quality([])["cer_pct"] is None
    assert timing([{"lag_ms": x} for x in (199, 200, 201)])["late"] == 1


def test_report_separates_replacement_latency_and_validates_complete_sessions():
    status = dict(
        active_sessions=0,
        forward_batches={},
        encoder_batches={},
        mixed_prefill_decode_batches=0,
        priority_steps=0,
    )
    run = dict(
        seconds=120,
        interval_s=30,
        before=status,
        after=status,
        idle={"footprint_mib": 12},
        idle_after_5s={"footprint_mib": 13},
    )
    samples = [dict(t_ms=i * 30000, footprint_mib=15 + i, rss_mib=10) for i in range(5)]
    sessions = [
        dict(
            session=i,
            lane=0,
            ordinal=i,
            segments=1,
            ok=True,
            half=i + 1,
            mode="finish",
            start_ms=t,
            stop_ms=t + 400,
            closed_ms=t + 500,
            steps=2,
            expected=2,
            capped=0,
            chars=10,
            errors=i,
            finish_lag_ms=90,
            audio_ms=400,
        )
        for i, t in enumerate((0, 60000))
    ]
    sessions[1]["paired_edits"] = 1
    updates = [
        dict(
            session=s["session"],
            lane=0,
            end_ms=end,
            due_ms=s["start_ms"] + end,
            lag_ms=50 + 160 * s["session"],
            confirm=0,
            send_lag_ms=1,
        )
        for s in sessions
        for end in (200, 400)
    ]
    stats = report(run, sessions, updates, samples)
    assert stats["overall"]["cer_pct"] == 5
    assert stats["around_replacement"]["late"] == stats["longest_late_streak"] == 2
    assert stats["away_from_replacement"]["p95_ms"] == 50
    assert stats["new_session_first_second"]["updates"] == 2
    assert stats["halves"][1]["footprint_avg_mib"] == 17.5
    assert stats["overall"]["confirm_p95_ms"] is None
    sessions[1]["expected"] += 1
    with pytest.raises(ValueError, match="Missing result"):
        report(run, sessions, updates, samples)


def test_rollover_splits_the_boundary_and_first_preview_from_the_next_second():
    stream = dict(
        session=0,
        ordinal=0,
        mode="finish",
        start_ms=0,
        stop_ms=41000,
        audio_ms=41000,
        segments=3,
    )
    events = [
        dict(session=0, due_ms=t, end_ms=t, lag_ms=lag)
        for t, lag in [(24000, 150), (24200, 212), (40000, 80), (40200, 208), (41000, 60)]
    ]
    stats = turnover([stream], events, [])
    assert stats["around_rollover"]["updates"] == 4
    assert stats["away_from_rollover"]["updates"] == 1
    assert stats["first_preview_after_rollover"]["late"] == 2
    stream["segments"] = 2
    with pytest.raises(ValueError, match="segment schedule"):
        turnover([stream], events, [])


def test_measured_rollover_separates_internal_cost_and_client_arrival_per_session():
    handoff = dict(
        session=5,
        lane=0,
        ordinal=1,
        end_ms=24000,
        segment=0,
        kept=2,
        cut=9,
        lexical_cut=10,
        cached=True,
        reason="attention",
        compute_ms=3.5,
    )
    updates = [
        dict(session=s, lane=0, end_ms=end, due_ms=end + 110, lag_ms=lag)
        for s, end, lag in [(5, 24000, 171), (5, 24200, 231), (4, 24200, 1), (5, 25000, 140)]
    ]
    stats, samples = handoff_metrics([handoff], updates)
    assert stats["count"] == stats["cached"] == stats["moved"] == 1
    assert stats["shifts"] == {-1: 1}
    assert stats["p95_ms"] == 3.5
    assert stats["last_full_round"]["p95_ms"] == 171
    assert stats["first_preview"]["p95_ms"] == 231
    assert stats["next_confirmation"]["p95_ms"] == 140
    assert samples[0]["due_ms"] == 24110
    # A cancelled stream can deliver a partial tail and no full post-cut chunk.
    stats, _ = handoff_metrics([handoff], updates[:1])
    assert stats["first_preview"]["updates"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        handoff_metrics([handoff, handoff], updates)
    with pytest.raises(ValueError, match="policy"):
        handoff_metrics([dict(handoff, kept=1)], updates)


def test_paired_previews_require_identical_capture_times_and_full_coverage():
    a = dict(lane=0, ordinal=2, end_ms=24000, due_ms=25000, cut=3, preview_ms=278.123)
    b = dict(a, preview_ms=82.789, prepared_audio=52)
    (pair,) = paired_previews([a], [b])
    assert pair["delta_ms"] == -195.334 and pair["cut_delta"] == 0
    assert pair["due_ms"] == 25200 and pair["prepared_audio"] == 52
    assert pair["handoff_end_ms"] == 24000 and pair["preview_end_ms"] == 24200
    result = preview_summary([pair])
    assert result["baseline"]["late"] == 1 and result["fast"]["late"] == 0
    assert result["prepared_audio_histogram"] == {52: 1}
    assert result["faster"] == 1 and result["changed_cuts"] == 0
    for change in (dict(end_ms=40000), dict(due_ms=25001), dict(preview_ms=None)):
        with pytest.raises(ValueError):
            paired_previews([a], [dict(b, **change)])


def test_schedule_pairs_lanes_and_ordinals_independent_of_connection_ids():
    case = dict(session=0, lane=1, ordinal=2, scheduled_ms=120, mode="cancel", audio_ms=13000)
    other = dict(case, session=1, lane=2, mode="finish", chars=48)
    expected = schedule([case, other])
    assert schedule([dict(other, session=0), dict(case, session=1)]) == expected
    for change in (dict(scheduled_ms=121), dict(audio_ms=12000), dict(mode="disconnect")):
        assert schedule([dict(case, **change), other]) != expected


def test_matched_rounds_ignore_unreturned_exits_and_check_input_clocks():
    left = {(1, 0, 200): dict(due_ms=205, lag_ms=90), (1, 0, 400): dict(due_ms=405, lag_ms=220)}
    right = {(1, 0, 200): dict(due_ms=205, lag_ms=110)}
    paired = matched_rounds(left, right)
    assert paired["matched"] == paired["lexical_only"] == 1
    assert paired["lexical_p95_ms"] == 90 and paired["median_delta_ms"] == 20
    right[1, 0, 200]["due_ms"] += 2
    with pytest.raises(ValueError, match="clocks"):
        matched_rounds(left, right)
