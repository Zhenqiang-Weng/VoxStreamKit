"""Audit repeated native M4 service comparisons on a single fixed four-lane clock."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .score_alignment_soak import analyze, matched_rounds, schedule
from .score_native_soak import (
    completed,
    distribution,
    first_clips,
    rank,
    reference_onsets,
    settings,
    summarize,
    timing,
)
from .score_soak import rows
from .score_tail_soak import STAGES
from .soak import save, write_rows

LABELS = ("before", "after")


def continuation_stats(clock):
    samples = list(clock.values())
    mixed = [r for r in samples if r["long_mixed_steps"]]
    steps = sum(r["continuations"] for r in samples)
    together = sum(r["mixed_steps"] for r in samples)
    hits = sum(r["long_mixed_steps"] for r in mixed)
    pure = steps - together
    if not 0 <= hits <= together <= steps:
        raise ValueError("Inconsistent mixed continuation counts")
    stats = dict(
        continuations=steps,
        mixed_steps=together,
        long_mixed_steps=hits,
        affected_rounds=len(mixed),
        long_mixed_wall_ms=round(sum(r["long_mixed_decode_ms"] for r in mixed), 3),
        mean_pure_step_ms=round(
            sum(r["decode_ms"] - r["mixed_decode_ms"] for r in samples) / pure, 3
        )
        if pure
        else None,
        retry_tokens=sum(r["retry_tokens"] for r in samples),
        retry_accepted=sum(r["retry_accepted"] for r in samples),
    )
    if "estimated_rows" in samples[0]:
        known = [r for r in samples if r["estimated_rows"]]
        stats["estimates"] = dict(
            known=len(known),
            exact=sum(r["estimated_rows"] == r["prefill_rows"] for r in known),
            unknown=len(samples) - len(known),
        )
        if any((r["largest_mixed_rows"] >= 48) != bool(r["long_mixed_steps"]) for r in samples):
            raise ValueError("Mixed step sizes disagree with the long prefill threshold")
    return stats


def read_run(folder):
    config, plan = settings(folder)
    before = json.loads((folder / "run.json").read_text())["before"]
    for field in ("backend", "latency_guard", "mlx_cache_limit_mib"):
        config[field] = before[field]
    if not (
        config["backend"].startswith("native/")
        and config["m4_ring"]
        and config["chunk_ms"] == 200
        and config["commit_ms"] == 1000
        and config["max_batch_size"] == 4
        and len(plan) == 4
    ):
        raise ValueError("Expected the M4 200/1000 ms four-lane native workload")
    stats, sessions, shifts, clock = analyze(folder, "lexical", write=False)
    stats = summarize(folder, stats, sessions, shifts, clock)
    # A finish packet may start a new window with less than 200 ms
    # remaining. It is a handoff but has no complete next preview.
    rollover = [h["preview_ms"] for h in shifts if h["preview_ms"] is not None]
    stats["rollovers"] = dict(total=len(shifts), without_preview=len(shifts) - len(rollover))
    if stats["trace"]:
        stats["trace"]["continuations"] = continuation_stats(clock)
    if stats["memory_mib"]["samples"] != 2401 or stats["limited"]:
        raise ValueError("Missing memory samples or truncated generations")
    memory = rows(folder / "memory.csv")
    for minute, entry in enumerate(stats["minutes"]):
        samples = [s["footprint_mib"] for s in memory if min(9, int(s["t_ms"] // 60000)) == minute]
        batch = [r for r in clock.values() if int(r["due_ms"] // 60000) == minute]
        entry.update(
            mean_mib=round(statistics.fmean(samples), 2),
            peak_mib=max(samples),
            confirm_p95_ms=rank(r["lag_ms"] for r in batch if r["confirm"]),
            preview_p95_ms=rank(r["lag_ms"] for r in batch if not r["confirm"]),
        )
    if sum(entry["n"] for entry in stats["minutes"]) != len(clock):
        raise ValueError("Unassigned updates in minute-level series")
    return dict(
        workload=(config, plan, schedule(sessions)),
        folder=folder,
        stats=stats,
        sessions=completed(sessions),
        clock=clock,
        rollover=rollover,
    )


def common_voice(plan, starts, groups):
    clips = first_clips(plan)
    if any(g.keys() != clips.keys() for g in groups):
        raise ValueError("Scored sessions differ from the planned recordings")
    # Hold the denominator fixed across *all* repeats in both arms.
    correct = [k for k in clips if all(g[k]["first_matches_reference"] for g in groups)]
    valid = {
        k: starts[clips[k]]
        for k in correct
        if all(g[k]["retained_first_end_ms"] >= starts[clips[k]] for g in groups)
    }
    return valid, dict(
        total=len(clips),
        correct_all=len(correct),
        early_excluded=len(correct) - len(valid),
        matched=len(valid),
        distinct_starts=len({clips[k] for k in valid}),
    )


def long_prefill_peers(clock, shared):
    """Recover new PCM blocks in a long mixed batch from the old service's clock."""

    def start(row):
        fields = ("due_ms", "send_lag_ms", "ingress_ms", "backlog_ms", "dispatch_ms")
        return sum(row[k] for k in fields)

    def duration(row):
        return row["prefill_ms"] + row["handoff_ms"]

    # The worker charges one identical step duration to each participant.
    # Also require the entire prefill to fall inside the continuation interval.
    # Allow 10 microseconds for the independent rounding of CSV timestamps.
    by_duration = defaultdict(list)
    for key in shared:
        by_duration[round(duration(clock[key]), 6)].append(key)
    peers = set()
    matched = 0
    for key in shared:
        old = clock[key]
        if old["long_mixed_steps"] != 1:
            continue  # An aggregate duration cannot identify individual steps.
        dt = old["long_mixed_decode_ms"]
        low = start(old) + duration(old)
        high = low + old["decode_ms"] + old["requeue_ms"]
        hits = [
            k
            for k in by_duration[round(dt, 6)]
            if k != key and low - 0.01 <= start(clock[k]) <= high - dt + 0.01
        ]
        times = [start(clock[k]) for k in hits]
        if times and max(times) - min(times) <= 0.01:
            matched += 1
            peers.update(hits)
    return matched, peers


def paired_rounds(before, after):
    # Do not compare a newly selected slow subset with an old slow subset.
    # Keep all the same lane/session/block positions in both arms.
    result = matched_rounds(before, after, labels=LABELS)
    shared = before.keys() & after.keys()
    result["median_delta_ms"] = round(
        rank((after[k]["lag_ms"] - before[k]["lag_ms"] for k in shared), 50), 3
    )
    for label, clock in zip(LABELS, (before, after), strict=True):
        result[label + "_p95_ms"] = rank(clock[k]["lag_ms"] for k in shared)
        result[label + "_late"] = sum(clock[k]["lag_ms"] > 200 for k in shared)
    sample = next(iter(before.values()))
    if "long_mixed_steps" in sample:
        cohorts = {
            field: [k for k in shared if before[k][field]]
            for field in ("mixed_steps", "long_mixed_steps")
        }
        if "long_mixed_decode_ms" in sample:
            matched, peers = long_prefill_peers(before, shared)
            result["long_with_peer"] = matched
            cohorts["long_prefill_peers"] = peers
        for field, affected in cohorts.items():
            result[field] = (
                {
                    label: dict(
                        latency=timing(clock[k] for k in affected),
                        prefill=distribution(clock[k]["prefill_ms"] for k in affected),
                        decode=distribution(clock[k]["decode_ms"] for k in affected),
                        dispatch=distribution(clock[k]["dispatch_ms"] for k in affected),
                        still_mixed=sum(clock[k][field] > 0 for k in affected)
                        if field != "long_prefill_peers"
                        else None,
                    )
                    for label, clock in zip(LABELS, (before, after), strict=True)
                }
                if affected
                else None
            )
    return result


def pooled(runs, valid):
    blocks = [r for run in runs for r in run["clock"].values()]
    memory = [m["footprint_mib"] for run in runs for m in rows(run["folder"] / "memory.csv")]
    first = []
    for run in runs:
        sessions = run["sessions"]
        values = [round(sessions[k]["retained_first_ms"] - t, 3) for k, t in valid.items()]
        run["stats"]["from_voice"] = distribution(values) if values else None
        first.extend(values)
    errors = sum(run["stats"]["quality"]["errors"] for run in runs)
    chars = sum(run["stats"]["quality"]["chars"] for run in runs)
    return dict(
        repeats=len(runs),
        replay_errors=errors,
        replay_chars=chars,
        replay_cer_pct=round(100 * errors / chars, 5),
        rounds=timing(blocks),
        preview=timing(r for r in blocks if not r["confirm"]),
        confirm=timing(r for r in blocks if r["confirm"]),
        first_after_rollover=distribution(t for r in runs for t in r["rollover"]),
        from_voice=distribution(first) if first else None,
        retained_first=distribution(
            s["retained_first_ms"] for run in runs for s in run["sessions"].values()
        ),
        mean_mib=round(statistics.fmean(memory), 2),
        peak_mib=max(memory),
        long_mixed_batches=sum(r["stats"]["scheduler"]["long_mixed_batches"] for r in runs),
        mixed_batches=sum(r["stats"]["scheduler"]["mixed_prefill_decode_batches"] for r in runs),
    )


def paired_summary(pairs):
    """Match individual blocks by position and whole minutes by replay time."""
    left, right = [], []
    deltas = defaultdict(list)
    for old, new in pairs:
        a, b = old["clock"], new["clock"]
        for k in a.keys() & b.keys():
            if a[k]["confirm"] != b[k]["confirm"]:
                raise ValueError("Confirmation schedules differ")
            left.append(a[k])
            right.append(b[k])
        for x, y in zip(old["stats"]["minutes"], new["stats"]["minutes"], strict=True):
            for metric in ("p95_ms", "preview_p95_ms", "confirm_p95_ms", "p99_ms"):
                deltas[metric].append(y[metric] - x[metric])
    return dict(
        common_rounds=dict(before=timing(left), after=timing(right)),
        minutes={
            metric: dict(
                n=len(values),
                faster=sum(x < 0 for x in values),
                slower=sum(x > 0 for x in values),
                min_delta_ms=round(min(values), 3),
                max_delta_ms=round(max(values), 3),
            )
            for metric, values in deltas.items()
        },
    )


def changes(before, after):
    """After minus before, with absolute differences for rates."""
    result = {}
    for name in ("rounds", "preview", "confirm", "first_after_rollover", "from_voice"):
        if before.get(name) and after.get(name):
            base = before[name]["p95_ms"]
            delta = after[name]["p95_ms"] - base
            result[name] = dict(
                p95_ms=round(delta, 3), p95_pct=round(100 * delta / base, 3) if base else None
            )
    result["timeout_pp"] = round(
        100
        * (
            after["rounds"]["over_200_ms"] / after["rounds"]["n"]
            - before["rounds"]["over_200_ms"] / before["rounds"]["n"]
        ),
        6,
    )
    result["replay_cer_pp"] = round(after["replay_cer_pct"] - before["replay_cer_pct"], 5)
    for key in ("mean_mib", "peak_mib", "long_mixed_batches", "mixed_batches"):
        result[key] = round(after[key] - before[key], 2)
    return result


def compare(pairs):
    paths = [p.resolve() for pair in pairs for p in pair]
    if not pairs or len(paths) != len(set(paths)):
        raise ValueError("Provide distinct run folders for each pair")
    pairs = [(read_run(a), read_run(b)) for a, b in pairs]
    reference = pairs[0][0]
    runs = [r for pair in pairs for r in pair]
    if any(r["workload"] != reference["workload"] for r in runs):
        raise ValueError("Different settings, PCM or session clock")
    config, plan, _ = reference["workload"]
    valid, subset = common_voice(plan, reference_onsets(), [r["sessions"] for r in runs])
    for run in runs:
        changed = [
            dict(
                lane=k[0],
                ordinal=k[1],
                chars=s["chars"],
                before=reference["sessions"][k]["errors"],
                errors=s["errors"],
            )
            for k, s in run["sessions"].items()
            if s["normalized_digest"] != reference["sessions"][k]["normalized_digest"]
        ]
        run["stats"]["different_text_from_first_baseline"] = changed
        run["stats"]["same_text_as_first_baseline"] = len(run["sessions"]) - len(changed)
        run["stats"]["late_blocks"] = [
            dict(
                lane=k[0],
                ordinal=k[1],
                end_ms=k[2],
                **{
                    field: row[field]
                    for field in ("due_ms", "lag_ms", "compute_ms", *STAGES)
                    if field in row
                },
            )
            for k, row in run["clock"].items()
            if row["lag_ms"] > 200
        ]
    totals = {
        label: pooled(group, valid)
        for label, group in zip(LABELS, zip(*pairs, strict=True), strict=True)
    }
    return dict(
        settings=config,
        quantile="nearest rank, pooled observations",
        voice_subset=subset,
        totals=totals,
        after_minus_before=changes(**totals),
        paired=paired_summary(pairs),
        pairs=[
            dict(
                before=a["stats"],
                after=b["stats"],
                paired=paired_rounds(a["clock"], b["clock"]),
            )
            for a, b in pairs
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", type=Path, nargs=2, action="append", required=True, metavar=("OLD", "NEW")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.pair)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "summary.json", report)
    write_rows(
        args.out / "minutes.csv",
        [
            dict(pair=i, build=label, minute=minute, **stats)
            for i, pair in enumerate(report["pairs"], 1)
            for label in LABELS
            for minute, stats in enumerate(pair[label]["minutes"], 1)
        ],
    )
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
