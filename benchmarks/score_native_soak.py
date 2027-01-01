"""Compare two M4 service runs without exporting audio or transcripts."""

import argparse
import json
import math
import statistics
from pathlib import Path

from .score_alignment_soak import analyze, indexed, matched_rounds, schedule
from .score_soak import rows
from .score_tail_soak import STAGES, account
from .soak import save, write_rows

SETTINGS = (
    "language",
    "encoding",
    "sample_rate",
    "channels",
    "chunk_ms",
    "commit_ms",
    "silence_ms",
    "silence_db",
    "rollback_tokens",
    "draft_tokens",
    "preview_cache",
    "fusion_rounds",
    "fast_rollover",
    "sentence_guard",
    "zh_numbers",
    "text_alignment",
    "mlx_prepacked",
    "mlx_wired_mib",
    "m4_ring",
    "max_sessions",
    "max_batch_size",
    "batch_wait_ms",
    "trace_latency",
    "guard_policy",
)


def rank(values, percentile=95):
    ordered = sorted(values)
    if not ordered or not 0 < percentile <= 100 or not all(math.isfinite(x) for x in ordered):
        raise ValueError("Expected finite samples and a percentile in (0, 100]")
    return ordered[math.ceil(percentile * len(ordered) / 100) - 1]


def distribution(values):
    values = list(values)
    return dict(
        n=len(values),
        p50_ms=rank(values, 50),
        p95_ms=rank(values),
        p99_ms=rank(values, 99),
        max_ms=rank(values, 100),
    )


def timing(rounds):
    latencies = [r["lag_ms"] for r in rounds]
    late = sum(v > 200 for v in latencies)
    return dict(
        **distribution(latencies),
        over_200_ms=late,
        timeout_pct=round(100 * late / len(latencies), 5),
    )


def timeline(folder):
    """Assign measurements to ten-second intervals, including the closing memory sample."""
    memory = rows(folder / "memory.csv")
    rounds = rows(folder / "updates.csv")
    for second in range(0, 600, 10):
        start, stop = second * 1000, (second + 10) * 1000
        if second == 590:
            stop = math.inf
        selected = [m["footprint_mib"] for m in memory if start <= m["t_ms"] < stop]
        yield dict(
            start_s=second,
            **timing(r for r in rounds if start <= r["due_ms"] < stop),
            mean_mib=round(statistics.fmean(selected), 2),
            peak_mib=max(selected),
        )


def trace_summary(clock):
    # Each input is charged the elapsed wall time it experienced in its batch.
    # Do not add the diagnostic background-overlap field to that total again.
    audited = [{**row, **account(row)} for row in clock.values()]
    fields = (*STAGES, "queue_ms", "response_ms", "dispatch_in_kv_ms")
    worst = sorted(audited, key=lambda r: -r["lag_ms"])[:5]
    return dict(
        max_residual_ms=max(r["residual_ms"] for r in audited),
        # The disjoint stage means sum to the client mean. Individual
        # stage percentiles generally represent different requests.
        mean_ms={k: round(statistics.fmean(r[k] for r in audited), 4) for k in (*STAGES, "lag_ms")},
        components={k: distribution(r[k] for r in audited) for k in fields},
        slowest=[{k: r[k] for k in ("lane", "due_ms", "end_ms", "lag_ms", *fields)} for r in worst],
    )


def completed(sessions):
    complete = indexed([s for s in sessions if s["mode"] == "finish"], "lane", "ordinal")
    for s in complete.values():
        if not s.get("normalized_digest") or not s.get("first_text_ms"):
            raise ValueError("Missing first-text observation or transcript digest")
    return complete


def retained_metrics(valid):
    # Early benchmarks only captured the first visible preview. Never use
    # it as a stand-in for a character that survived all later revisions.
    observed = [s for s in valid.values() if "retained_first_ms" in s]
    if not observed:
        return None
    matched = [s for s in observed if s["first_matches_reference"]]
    return dict(
        **distribution(s["retained_first_ms"] for s in observed),
        missing=len(valid) - len(observed),
        later_than_preview=sum(s["retained_first_ms"] > s["first_text_ms"] for s in observed),
        after_pcm=distribution(
            round(s["retained_first_ms"] - s["retained_first_end_ms"], 3) for s in observed
        ),
        reference_matches=distribution(s["retained_first_ms"] for s in matched)
        if matched
        else None,
    )


def reference_onsets():
    """Silero labels follow the three original clip manifests in soak.corpus order."""
    root = Path(__file__).parent
    starts = []
    for source in ("fleurs", "fleurs2", "fleurs3"):
        suffix = "" if source == "fleurs" else "-" + source
        prefix = "" if source == "fleurs" else source + "-"
        labels = indexed(rows(root / "results" / "realtime" / f"speech{suffix}.csv"), "source")
        manifest = (root / f"{source}-clips.tsv").read_text().splitlines()
        for i, line in enumerate(manifest):
            duration = int(line.split("\t")[1]) / 16
            label = labels[prefix + f"clip{i:02d}",]
            if label["duration_ms"] != duration or not 0 <= label["voice_start_ms"] < duration:
                raise ValueError(f"Mismatched speech reference for {source} clip {i}")
            starts.append(label["voice_start_ms"])
    return starts


def first_clips(plan):
    """Map each scored connection to the clip containing its first speech."""
    first_ids = {}
    for lane, info in enumerate(plan):
        repeated = info["repeated"]
        cases = [*repeated, info["bridge"], *repeated, info["tail"]]
        for ordinal, case in enumerate(cases):
            if case["mode"] == "finish":
                first_ids[lane, ordinal] = case["ids"][0]
    return first_ids


def from_voice(plan, starts, left, right):
    """Do not time a wrong character or one guessed before any voiced audio arrived."""
    first_ids = first_clips(plan)
    if first_ids.keys() != left.keys() or first_ids.keys() != right.keys():
        raise ValueError("Missing completed sessions from the replay plan")
    onsets = {k: starts[i] for k, i in first_ids.items()}
    correct = [
        k for k in left if all(group[k].get("first_matches_reference") for group in (left, right))
    ]
    valid = [
        k
        for k in correct
        if all(group[k]["retained_first_end_ms"] >= onsets[k] for group in (left, right))
    ]
    result = dict(
        scored=len(left),
        correct_both=len(correct),
        early_excluded=len(correct) - len(valid),
        distinct_starts=len({first_ids[k] for k in valid}),
    )
    for name, group in (("python", left), ("native", right)):
        result[name] = dict(
            preview_before_voice=sum(group[k]["first_text_end_ms"] < onsets[k] for k in group),
            latency=distribution(round(group[k]["retained_first_ms"] - onsets[k], 3) for k in valid)
            if valid
            else None,
        )
    return result


def settings(folder):
    info = json.loads((folder / "run.json").read_text())
    before = info["before"]
    if not info.get("fixed_clock") or info["seconds"] != 600:
        raise ValueError("Use the ten-minute fixed-clock workload")
    if before["tts"] or before["translation_targets"]:
        raise ValueError("Compare ASR-only processes")
    return (
        {
            **{k: info[k] for k in ("seed", "seconds", "interval_s")},
            **{k: before[k] for k in SETTINGS},
        },
        json.loads((folder / "plan.json").read_text()),
    )


def summarize(folder, stats, sessions, handoffs, clock):
    info = json.loads((folder / "run.json").read_text())
    after = info["after"]
    valid = completed(sessions)
    memory = rows(folder / "memory.csv")
    memory_trace = [m["footprint_mib"] for m in memory]
    if stats["active_after"] or after.get("failed_requests") or after["preparation_failures"]:
        raise ValueError("Stream leak or inference failure")
    return dict(
        backend=info["before"]["backend"],
        startup_ms=info["before"].get("startup_ms"),
        prewarmed_slots=info["before"].get("prewarmed_slots"),
        connections=stats["modes"],
        occupied_four_pct=stats["four_input_pct"],
        audio_s=stats["audio_s"],
        scored_audio_s=stats["scored_audio_s"],
        quality={k: stats["overall"][k] for k in ("scored", "errors", "chars", "cer_pct")},
        first_text=distribution(s["first_text_ms"] for s in valid.values()),
        retained_first=retained_metrics(valid),
        first_stable=distribution(s["first_stable_ms"] for s in valid.values()),
        first_text_after_pcm=distribution(
            round(s["first_text_ms"] - s["first_text_end_ms"], 3) for s in valid.values()
        ),
        startup_rounds=timing(
            r for (_, ordinal, end), r in clock.items() if ordinal == 0 and end == 200
        ),
        all_rounds=timing(clock.values()),
        trace=trace_summary(clock) if info["before"]["trace_latency"] else None,
        four_live=timing(
            r
            for r in clock.values()
            if sum(s["start_ms"] <= r["due_ms"] <= s["stop_ms"] for s in sessions) == 4
        ),
        completed_rounds=timing(r for (lane, ix, _), r in clock.items() if (lane, ix) in valid),
        confirmations=timing(r for r in clock.values() if r["confirm"]),
        previews=timing(r for r in clock.values() if not r["confirm"]),
        first_after_rollover=distribution(
            h["preview_ms"] for h in handoffs if h["preview_ms"] is not None
        ),
        finish=distribution(s["finish_lag_ms"] for s in valid.values()),
        compute=distribution(r["compute_ms"] for r in clock.values()),
        send_lag=distribution(r["send_lag_ms"] for r in clock.values()),
        minutes=[
            timing(r for r in clock.values() if i * 60000 <= r["due_ms"] < (i + 1) * 60000)
            for i in range(10)
        ],
        memory_mib=dict(
            samples=len(memory_trace),
            idle=stats["footprint_before_mib"],
            mean=round(statistics.fmean(memory_trace), 2),
            p95=rank(memory_trace),
            peak=max(memory_trace),
            first_half_mean=round(statistics.fmean(memory_trace[:1200]), 2),
            second_half_mean=round(statistics.fmean(memory_trace[1200:2400]), 2),
            idle_after_5s=stats["footprint_after_mib"],
            rss_peak=stats["rss_peak_mib"],
        ),
        scheduler={
            k: after[k]
            for k in (
                "active_sessions",
                "asr_model_instances",
                "opened_sessions",
                "pool_slots_used",
                "pool_reuses",
                "forward_batches",
                "encoder_batches",
                "mixed_prefill_decode_batches",
                "prepared_audio_tokens",
                "foreground_audio_tokens",
                "preparation_failures",
                "failed_requests",
                "m4_ring_wrapped",
                "m4_ring_grows",
                "priority_steps",
                "deferred_preparations",
                "deadline_preparations",
                "long_mixed_batches",
            )
            if k in after
        },
        unreturned_at_exit=stats["unreturned_at_exit"],
        start_after_clock=stats["late_starts"],
        limited=stats["capped"],
    )


def compare(python, native):
    config, plan = settings(python)
    if settings(native) != (config, plan):
        raise ValueError("Different settings or replay plans")
    a, b = [analyze(path, "lexical", write=False) for path in (python, native)]
    if schedule(a[1]) != schedule(b[1]):
        raise ValueError("Different PCM, connection modes or entry times")
    left, right = completed(a[1]), completed(b[1])
    paired = matched_rounds(a[3], b[3], labels=("python", "native"))
    common = a[3].keys() & b[3].keys()
    paired["median_delta_ms"] = round(
        rank((b[3][k]["lag_ms"] - a[3][k]["lag_ms"] for k in common), 50), 3
    )
    for name, item in (("python", a), ("native", b)):
        paired[f"{name}_p95_ms"] = rank(item[3][k]["lag_ms"] for k in common)
        paired[f"{name}_late"] = sum(item[3][k]["lag_ms"] > 200 for k in common)
    paired["same_normalized_text"] = sum(
        left[k]["normalized_digest"] == right[k]["normalized_digest"] for k in left
    )
    paired["better_cer"] = sum(left[k]["errors"] > right[k]["errors"] for k in left)
    paired["worse_cer"] = sum(left[k]["errors"] < right[k]["errors"] for k in left)
    valid = [
        k
        for k in left
        if left[k].get("first_matches_reference") and right[k].get("first_matches_reference")
    ]
    if valid:
        paired["retained_correct"] = {
            label: distribution(group[k]["retained_first_ms"] for k in valid)
            for label, group in (("python", left), ("native", right))
        }
        paired["from_voice"] = from_voice(plan, reference_onsets(), left, right)
    return dict(
        settings=config,
        quantile="nearest rank",
        paired=paired,
        python=summarize(python, *a),
        native=summarize(native, *b),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, help="Optional ten-second latency and memory CSV")
    args = parser.parse_args()
    result = compare(args.python, args.native)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, result)
    if args.timeline:
        args.timeline.parent.mkdir(exist_ok=True, parents=True)
        write_rows(
            args.timeline,
            [
                dict(service=name, **sample)
                for name, path in (("python", args.python), ("native", args.native))
                for sample in timeline(path)
            ],
        )
    for name in ("python", "native"):
        stats = result[name]
        print(name, stats["quality"], stats["first_text"], stats["retained_first"])
        print(stats["all_rounds"], stats["memory_mib"])
    print(result["paired"])


if __name__ == "__main__":
    main()
