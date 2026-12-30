from collections import Counter

import pytest

from benchmarks.score_soak import concurrency, quality, report, timing, turnover

pytest.importorskip("websockets.asyncio.client")
from benchmarks import m4_fusion
from benchmarks.m4_fusion import overlap_times
from benchmarks.soak import RATE, plan, score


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
