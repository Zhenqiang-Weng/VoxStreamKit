import pytest

pytest.importorskip("websockets")
from benchmarks.score_native_soak import completed, rank, timing


def test_rank_and_strict_200ms_deadline():
    assert rank(range(1, 21)) == 19
    assert rank(range(1, 22)) == 20
    measured = timing({"lag_ms": x} for x in [100, 200, 201, 250])
    assert measured["over_200_ms"] == 2
    assert measured["timeout_pct"] == 50
    with pytest.raises(ValueError):
        rank([])
    with pytest.raises(ValueError):
        rank([float("nan")])


def test_cancelled_connections_not_in_first_text_or_cer():
    finished = dict(lane=3, ordinal=1, mode="finish", first_text_ms=217.25, normalized_digest="abc")
    cancelled = dict(lane=0, ordinal=3, mode="cancel")
    assert completed([finished, cancelled]) == {(3, 1): finished}
    with pytest.raises(ValueError):
        completed([{**finished, "first_text_ms": None}])


def test_first_character_drops_filler_and_retractions():
    from benchmarks.soak import FirstCharacter

    meta, seen = {}, FirstCharacter()
    for index, value in enumerate(["嗯。", "。", "你", "", "你好", "你。", "你好。", "后"]):
        event = dict(
            text=value,
            type="final" if index in {6, 7} else "partial",
            end_ms=200 * (index + 1),
        )
        seen.observe(meta, event, event["end_ms"] + 38)
    assert seen.char == "你"
    assert meta == {"retained_first_ms": 1038, "retained_first_end_ms": 1000}


def test_first_character_ignores_empty_segments_and_records_missing():
    from benchmarks.score_native_soak import retained_metrics
    from benchmarks.soak import FirstCharacter

    observed, seen = {"first_text_ms": 210, "first_matches_reference": True}, FirstCharacter()
    seen.observe(observed, dict(type="final", text="。", end_ms=200), 210)
    assert not seen.locked
    seen.observe(observed, dict(type="partial", text="Ａ。", end_ms=400), 455)
    seen.observe(observed, dict(type="final", text="a sentence", end_ms=600), 631)
    metrics = retained_metrics({1: observed, 2: {}})
    assert metrics["missing"] == 1 and metrics["later_than_preview"] == 1
    assert metrics["p95_ms"] == 455
    assert metrics["reference_matches"]["n"] == 1
    assert metrics["after_pcm"]["p95_ms"] == 55


def test_timeline_uses_pcm_deadlines_and_includes_last_memory_sample(tmp_path):
    from benchmarks.score_native_soak import timeline
    from benchmarks.soak import write_rows

    updates = [dict(due_ms=i * 10000 + 1, lag_ms=10) for i in range(60)]
    updates.append(dict(due_ms=10000, lag_ms=201))
    memory = [dict(t_ms=i * 10000 + 1, footprint_mib=100) for i in range(61)]
    memory[-1]["footprint_mib"] = 120
    write_rows(tmp_path / "updates.csv", updates)
    write_rows(tmp_path / "memory.csv", memory)
    buckets = list(timeline(tmp_path))
    assert len(buckets) == 60
    assert sum(b["n"] for b in buckets) == len(updates)
    assert buckets[0]["max_ms"] == 10
    assert buckets[1]["over_200_ms"] == 1
    assert buckets[-1]["mean_mib"] == 110 and buckets[-1]["peak_mib"] == 120


def test_trace_breakdown_excludes_overlap_and_rejects_missing_time():
    from benchmarks.score_native_soak import trace_summary
    from benchmarks.score_tail_soak import STAGES

    row = dict.fromkeys(STAGES, 0)
    row.update(
        lane=2,
        due_ms=1000,
        end_ms=1000,
        dispatch_ms=12,
        requeue_ms=7,
        prefill_ms=35,
        decode_ms=30,
        return_ms=1,
        dispatch_in_kv_ms=9,
        lag_ms=85,
    )
    stats = trace_summary({(2, 0, 1000): row})
    assert stats["components"]["queue_ms"]["p95_ms"] == 19
    assert sum(stats["mean_ms"][k] for k in STAGES) == stats["mean_ms"]["lag_ms"]
    assert stats["max_residual_ms"] == 0
    assert stats["slowest"][0]["response_ms"] == 1
    with pytest.raises(ValueError):
        trace_summary({(2, 0, 1000): dict(row, lag_ms=86)})


def test_voice_latency_matches_paired_correct_first_characters_after_the_onset():
    from benchmarks.score_native_soak import from_voice, reference_onsets

    assert len(reference_onsets()) == 48
    plan = [
        dict(
            repeated=[dict(mode="finish", ids=[1, 0]), dict(mode="finish", ids=[0])],
            bridge=dict(mode="cancel"),
            tail=dict(mode="disconnect"),
        )
    ]
    sample = dict(
        first_matches_reference=True,
        first_text_end_ms=200,
        retained_first_end_ms=1200,
        retained_first_ms=1234,
    )
    a = {(0, i): sample for i in [0, 1, 3, 4]}
    b = dict(a)
    b[0, 3] = dict(sample, first_matches_reference=False)
    b[0, 1] = dict(sample, retained_first_end_ms=200)
    b[0, 4] = dict(sample, retained_first_ms=1256)
    scores = from_voice(plan, [800, 1000], a, b)
    assert scores["scored"] == 4 and scores["correct_both"] == 3
    assert scores["early_excluded"] == 1 and scores["distinct_starts"] == 2
    assert scores["python"]["preview_before_voice"] == 4
    assert scores["native"]["latency"]["n"] == 2
    assert scores["python"]["latency"]["p95_ms"] == 434
    assert scores["native"]["latency"]["p95_ms"] == 456
    with pytest.raises(ValueError):
        from_voice(plan, [800, 1000], a, {})
