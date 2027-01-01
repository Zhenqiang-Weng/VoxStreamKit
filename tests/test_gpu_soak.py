import pytest

pytest.importorskip("websockets")
from benchmarks.native_tail import final_connections, locate
from benchmarks.score_gpu_soak import (
    changes,
    common_voice,
    compare,
    continuation_stats,
    long_prefill_peers,
    paired_rounds,
    paired_summary,
)
from benchmarks.score_soak import rows
from benchmarks.soak import write_rows


def test_timing_csv_round_trip_for_small_residuals(tmp_path):
    capture = [dict(residual_ms=0.00003, due_ms=592280.417, lane=1, mode="disconnect")]
    path = tmp_path / "timing.csv"
    write_rows(path, capture)
    assert rows(path) == capture


def test_compare_tracks_same_block_even_when_it_no_longer_mixes():
    def observation(at, lag, mixed):
        return dict(
            due_ms=at,
            lag_ms=lag,
            mixed_steps=mixed,
            long_mixed_steps=mixed,
            dispatch_ms=4,
            prefill_ms=1,
            decode_ms=lag - 4,
        )

    before = {i: observation(i * 200, 201 if i == 0 else 45, i == 0) for i in range(21)}
    after = {i: observation(i * 200, 43 if i == 0 else 30, i == 4) for i in range(20)}
    stats = paired_rounds(before, after)
    assert stats["matched"] == 20
    assert stats["before_only"] == 1 and stats["after_only"] == 0
    assert stats["before_late"] == 1 and stats["after_late"] == 0
    assert stats["before_p95_ms"] == 45
    assert stats["after_p95_ms"] == 30
    assert stats["long_mixed_steps"]["after"]["latency"]["p95_ms"] == 43
    assert stats["long_mixed_steps"]["after"]["still_mixed"] == 0
    after[0]["due_ms"] += 15
    with pytest.raises(ValueError, match="clock"):
        paired_rounds(before, after)


def test_voice_denominator_uses_every_repeat():
    plan = [
        dict(
            repeated=[dict(mode="finish", ids=[1]), dict(mode="finish", ids=[0])],
            bridge=dict(mode="cancel"),
            tail=dict(mode="disconnect"),
        )
    ]
    groups = [
        {
            (0, i): dict(first_matches_reference=True, retained_first_end_ms=1500)
            for i in (0, 1, 3, 4)
        }
        for _ in range(6)
    ]
    groups[1][0, 0]["first_matches_reference"] = False
    groups[-1][0, 1]["retained_first_end_ms"] = 200
    valid, counts = common_voice(plan, [300, 400], groups)
    assert valid == {(0, 3): 400, (0, 4): 300}
    assert counts == dict(total=4, correct_all=3, early_excluded=1, matched=2, distinct_starts=2)
    groups[-1].pop((0, 4))
    with pytest.raises(ValueError, match="sessions"):
        common_voice(plan, [300, 400], groups)


def test_pooled_pairs_match_within_repeats_and_keep_complete_minutes():
    def run(lags):
        return dict(
            clock={k: dict(lag_ms=v, confirm=False) for k, v in enumerate(lags)},
            stats=dict(
                minutes=[
                    {k: max(lags) for k in ("p95_ms", "preview_p95_ms", "confirm_p95_ms", "p99_ms")}
                ]
            ),
        )

    pairs = [(run([40, 210]), run([50])), (run([70]), run([80, 220]))]
    summary = paired_summary(pairs)
    common = summary["common_rounds"]
    assert common["before"]["n"] == common["after"]["n"] == 2
    assert common["before"]["p95_ms"] == 70 and common["after"]["p95_ms"] == 80
    assert summary["minutes"]["p95_ms"] == dict(
        n=2, faster=1, slower=1, min_delta_ms=-160, max_delta_ms=150
    )
    pairs[0][0]["clock"][0]["confirm"] = True
    with pytest.raises(ValueError, match="Confirmation schedules"):
        paired_summary(pairs)


def test_repeated_directory_is_not_a_replication(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        compare([(tmp_path, tmp_path)])


def test_final_connections_preserve_each_tail_sample_and_clock():
    sessions, plan = [], []
    for lane in range(4):
        duration = 20534.875 - lane * 20
        mode = "disconnect" if lane == 1 else "cancel"
        plan.append(dict(repeated=[None] * lane, tail=dict(mode=mode, until=600, ids=[lane])))
        sessions.append(
            dict(
                lane=lane,
                ordinal=2 * lane + 1,
                scheduled_ms=600000 - duration + 0.03,
                audio_ms=duration,
                mode=mode,
            )
        )
    tails = final_connections(plan, list(reversed(sessions)))
    for i, (s, case) in enumerate(tails):
        assert int(case.seconds * 16000) == s["audio_ms"] * 16
        assert case.ids == (i,) and case.mode == sessions[i]["mode"]
    sessions[2]["scheduled_ms"] -= 200
    with pytest.raises(ValueError, match="Mismatched"):
        final_connections(plan, sessions)
    with pytest.raises(ValueError, match="Missing"):
        final_connections(plan, sessions[:1])
    row = dict(lane=1, end_ms=12000)
    assert locate([row], 1, 12000) == row
    with pytest.raises(ValueError, match="duplicated"):
        locate([row, row], 1, 12000)


def test_step_time_excludes_mixed_work_and_counts_rows_per_affected_request():
    mixed = dict(
        continuations=3,
        mixed_steps=2,
        long_mixed_steps=1,
        decode_ms=82,
        mixed_decode_ms=74,
        long_mixed_decode_ms=49,
        retry_tokens=1,
        retry_accepted=0,
        estimated_rows=20,
        prefill_rows=20,
        largest_mixed_rows=48,
    )
    step = dict(mixed, continuations=2, decode_ms=74, estimated_rows=0)
    counts = continuation_stats({1: mixed, 2: step})
    assert counts["mean_pure_step_ms"] == 8
    assert counts["long_mixed_wall_ms"] == 98
    assert counts["estimates"] == {"known": 1, "exact": 1, "unknown": 1}
    with pytest.raises(ValueError, match="threshold"):
        continuation_stats({1: dict(mixed, largest_mixed_rows=47)})
    with pytest.raises(ValueError, match="counts"):
        continuation_stats({1: dict(mixed, mixed_steps=0)})


def test_changes_are_signed_and_timeout_is_percentage_points():
    base = dict(
        rounds=dict(n=1000, over_200_ms=1, p95_ms=80),
        preview=None,
        confirm=None,
        from_voice=None,
        mean_mib=1410,
        peak_mib=1590,
        replay_cer_pct=7.8,
        long_mixed_batches=100,
        mixed_batches=600,
    )
    updated = dict(
        base, rounds=dict(n=999, over_200_ms=0, p95_ms=60), replay_cer_pct=7.75, mean_mib=1411
    )
    diff = changes(base, updated)
    assert diff["timeout_pp"] == -0.1
    assert diff["rounds"] == dict(p95_ms=-20, p95_pct=-25)
    assert diff["replay_cer_pp"] == -0.05
    assert diff["mean_mib"] == 1


def test_match_peers_by_duration_and_clock_excluding_ambiguous_or_aggregate_steps():
    old = dict(
        due_ms=100,
        send_lag_ms=1,
        ingress_ms=1,
        backlog_ms=0,
        dispatch_ms=3,
        prefill_ms=20,
        handoff_ms=0,
        requeue_ms=0,
        decode_ms=60,
        long_mixed_steps=1,
        long_mixed_decode_ms=40,
    )
    peer = dict(old, due_ms=120, prefill_ms=38, handoff_ms=2, long_mixed_steps=0)
    group = {
        "old": old,
        "a": peer,
        "b": dict(peer, due_ms=120.001),
        "earlier": dict(peer, due_ms=115),
    }
    assert long_prefill_peers(group, group.keys()) == (1, {"a", "b"})
    group["another"] = dict(peer, due_ms=140)
    assert long_prefill_peers(group, group.keys()) == (0, set())
    group.pop("another")
    old["long_mixed_steps"] = 2
    assert long_prefill_peers(group, group.keys()) == (0, set())
