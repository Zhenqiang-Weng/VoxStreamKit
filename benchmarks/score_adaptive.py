"""Match every missed 200 ms deadline, including newly late or cancelled rounds."""

import argparse
import json
from pathlib import Path

from .score_alignment_soak import analyze, indexed, matched_rounds, parameters, schedule
from .score_soak import pct, timing
from .score_tail_soak import account, first_previews, stage_stats
from .soak import save, write_rows


def side(row):
    info = account(row)
    result = dict(
        lag_ms=row["lag_ms"],
        inbound_ms=round(row["send_lag_ms"] + row["ingress_ms"], 4),
        queue_ms=info["queue_ms"],
        kv_ms=row["kv_ms"],
        handoff_ms=row["handoff_ms"],
        prefill_ms=row["prefill_ms"],
        decode_ms=row["decode_ms"],
        response_ms=info["response_ms"],
        steps=row["continuations"],
    )
    for k in (
        "mixed_steps",
        "mixed_decode_ms",
        "long_mixed_steps",
        "long_mixed_decode_ms",
        "worker_cpu_ms",
        "retry_tokens",
        "retry_accepted",
    ):
        if k in row:
            result[k] = row[k]
    return result


def outliers(baseline, current):
    # A cancelled socket can miss the last response. Keep unmatched misses visible.
    for key in sorted(baseline.keys() | current.keys()):
        left, right = baseline.get(key), current.get(key)
        a = left is not None and left["lag_ms"] > 200
        b = right is not None and right["lag_ms"] > 200
        if not (a or b):
            continue
        source = left or right
        item = dict(
            lane=key[0],
            ordinal=key[1],
            end_ms=key[2],
            due_ms=source["due_ms"],
            confirm=source["confirm"],
            previous_late=int(a),
            current_late=int(b),
        )
        for name, row in (("previous", left), ("current", right)):
            if row:
                item.update({f"{name}_{k}": v for k, v in side(row).items()})
        yield item


def validate_trace(row):
    if not 0 <= row["mixed_steps"] <= row["continuations"]:
        raise ValueError("Invalid mixed continuation count")
    if not 0 <= row["mixed_decode_ms"] <= row["decode_ms"] + 0.001:
        raise ValueError("Mixed continuation exceeds decode time")
    if not 0 <= row.get("long_mixed_steps", 0) <= row["mixed_steps"]:
        raise ValueError("Invalid long prefill count")
    if not 0 <= row.get("long_mixed_decode_ms", 0) <= row["mixed_decode_ms"] + 0.001:
        raise ValueError("Long prefill exceeds mixed continuation time")
    if not 0 <= row.get("retry_accepted", 0) <= row.get("retry_tokens", 0) <= 3:
        raise ValueError("Invalid continuation draft")
    return account(row)["residual_ms"]


def ring_stats(run, clock):
    before, after = run["before"], run["after"]
    if not after.get("m4_ring") or after.get("m4_experimental"):
        raise ValueError("Expected a dedicated ring run")
    counters = {
        key: after[key] - before[key]
        for key in (
            "m4_ring_tiled",
            "m4_ring_wrapped",
            "m4_ring_grows",
            "protected_decode_steps",
            "priority_steps",
            "long_mixed_batches",
            "mixed_prefill_decode_batches",
        )
    }
    if not 0 < counters["m4_ring_wrapped"] <= counters["m4_ring_tiled"]:
        raise ValueError("The soak did not exercise circular attention")
    mixed = [r for r in clock.values() if r["mixed_steps"]]
    heavy = [r for r in clock.values() if r["long_mixed_steps"]]
    late = [r for r in clock.values() if r["lag_ms"] > 200]
    return dict(
        counters=counters,
        mixed=timing(mixed),
        long_mixed=timing(heavy),
        long_mixed_p95_ms=pct([r["long_mixed_decode_ms"] for r in heavy], 95),
        without_long_mixed=timing([r for r in clock.values() if not r["long_mixed_steps"]]),
        max_late_for_target=len(clock) // 1000,
        within_target=len(late) * 1000 <= len(clock),
    )


def compare(baseline, current):
    runs = [json.loads((p / "run.json").read_text()) for p in (baseline, current)]
    for run in runs:
        cfg = run["before"]
        if not (
            run["seconds"] == 600
            and cfg["fast_rollover"]
            and cfg["trace_latency"]
            and cfg["guard_policy"] == "adaptive"
            and cfg["chunk_ms"] == 200
            and cfg["commit_ms"] == 1000
            and cfg["max_batch_size"] == 4
        ):
            raise ValueError("Expected traced adaptive runs at 200/1000 ms")
    if (
        parameters(baseline, runs[0]) != parameters(current, runs[1])
        or runs[0]["before"]["mlx_wired_mib"] != runs[1]["before"]["mlx_wired_mib"]
    ):
        raise ValueError("Mismatched inference settings or replay plan")
    old, left, before, previous = analyze(baseline, "lexical", write=False)
    new, right, after, clock = analyze(current, "lexical")
    if schedule(left) != schedule(right):
        raise ValueError("Mismatched session schedule")
    rounds = matched_rounds(previous, clock, labels=("previous", "current"))
    prior = first_previews(before, list(previous.values()))
    fresh = first_previews(after, list(clock.values()))
    if prior.keys() != fresh.keys():
        raise ValueError("Non-matching window boundaries")
    cuts = indexed(before, "lane", "ordinal", "end_ms")
    errors = indexed(left, "lane", "ordinal")
    changed = [
        dict(
            lane=s["lane"],
            ordinal=s["ordinal"],
            previous=errors[s["lane"], s["ordinal"]]["errors"],
            current=s["errors"],
        )
        for s in right
        if s["mode"] == "finish" and s["errors"] != errors[s["lane"], s["ordinal"]]["errors"]
    ]
    slow = sorted(outliers(previous, clock), key=lambda r: r["due_ms"])
    previews = sorted(
        (dict(**p, previous_ms=prior[k]["lag_ms"]) for k, p in fresh.items()),
        key=lambda p: p["due_ms"],
    )
    late = [r for r in clock.values() if r["lag_ms"] > 200]
    retry = [r for r in clock.values() if r.get("retry_tokens")]
    previous_long = [
        clock[k] for k in previous.keys() & clock.keys() if previous[k]["continuations"] >= 6
    ]
    stats = dict(
        previous=old["overall"],
        current=new["overall"],
        matched=rounds,
        previous_first=old["handoff"]["first_preview"],
        current_first=stage_stats(previews),
        changed_errors=changed,
        changed_cuts=sum(
            h["cut"] != cuts[h["lane"], h["ordinal"], h["end_ms"]]["cut"] for h in after
        ),
        previous_misses_matched=timing(
            [clock[k] for k in clock.keys() & previous.keys() if previous[k]["lag_ms"] > 200]
        ),
        new_misses=sum(r["current_late"] and not r["previous_late"] for r in slow),
        long_decode=timing([r for r in clock.values() if r["continuations"] >= 6]),
        previous_long_decode_matched=timing(previous_long),
        previous_long_decode_retried=sum(r.get("retry_tokens", 0) > 0 for r in previous_long),
        mixed_misses=sum(r["mixed_steps"] > 0 for r in late),
        retry_rounds=len(retry),
        retry_tokens=sum(r["retry_tokens"] for r in retry),
        retry_accepted=sum(r["retry_accepted"] for r in retry),
        worker_cpu_p50_ms=pct([r["worker_cpu_ms"] for r in clock.values()], 50),
        worker_cpu_p95_ms=pct([r["worker_cpu_ms"] for r in clock.values()], 95),
        max_accounting_error_ms=max(validate_trace(r) for r in clock.values()),
    )
    if runs[1]["before"].get("m4_ring"):
        stats["ring"] = ring_stats(runs[1], clock)
    save(current / "comparison.json", stats)
    write_rows(current / "first_previews.csv", previews)
    write_rows(current / "outliers.csv", slow)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.current), indent=2))
