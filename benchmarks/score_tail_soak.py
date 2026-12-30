"""Audit shared-clock latency accounting and match the previous M4 outliers."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .score_alignment_soak import analyze, indexed, matched_rounds, parameters, schedule
from .score_soak import pct, rows, timing
from .soak import save, write_rows

STAGES = (
    "send_lag_ms",
    "ingress_ms",
    "backlog_ms",
    "dispatch_ms",
    "requeue_ms",
    "peer_kv_ms",
    "kv_ms",
    "handoff_ms",
    "prefill_ms",
    "decode_ms",
    "publish_ms",
    "return_ms",
)


def account(row):
    """Disjoint client wall-time buckets. Background KV and its overlap are diagnostics."""
    error = abs(sum(row[k] for k in STAGES) - row["lag_ms"])
    if min(row[k] for k in STAGES) < -0.001 or error > 0.003:
        raise ValueError(f"Invalid round timing at {row['due_ms']} ms")
    if not 0 <= row["dispatch_in_kv_ms"] <= row["dispatch_ms"] + 0.001:
        raise ValueError("Background overlap exceeds dispatch wait")
    return dict(
        queue_ms=round(sum(row[k] for k in STAGES[2:6]), 4),
        response_ms=round(row["publish_ms"] + row["return_ms"], 4),
        residual_ms=round(error, 5),
    )


def first_previews(handoffs, updates):
    timeline = indexed(updates, "session", "end_ms")
    first = {}
    for h in handoffs:
        end = h["end_ms"] + 200
        u = timeline[h["session"], end]
        key = (h["lane"], h["ordinal"], end)
        if u["lane"] != h["lane"] or key in first or u["confirm"]:
            raise ValueError("Bad preview identity")
        if abs(h["compute_ms"] - u["handoff_ms"]) > 0.001:
            raise ValueError("Handoff charged to wrong round")
        if not 0 <= u["rebuilt_tokens"] <= h["prepared_audio"]:
            raise ValueError("Foreground KV exceeds total adopted KV")
        if h["prepared_audio"] + u["replayed_audio"] != 104:
            raise ValueError("Missing retained audio")
        first[key] = dict(
            **u,
            **account(u),
            ordinal=h["ordinal"],
            background_tokens=h["prepared_audio"] - u["rebuilt_tokens"],
        )
    return first


def stage_stats(previews):
    result = timing(previews)
    result["background_tokens"] = dict(Counter(p["background_tokens"] for p in previews))
    result["fused_replays"] = sum(p["replayed_audio"] > 0 for p in previews)
    result["stages"] = {}
    for k in (*STAGES, "queue_ms", "response_ms", "background_kv_ms", "dispatch_in_kv_ms"):
        values = [p[k] for p in previews]
        result["stages"][k] = {f"p{q}": pct(values, q) for q in (50, 95, 99, 100)}
    return result


def compare(baseline, current, control):
    runs = [json.loads((p / "run.json").read_text()) for p in (baseline, current, control)]
    if not all(r["before"]["fast_rollover"] for r in runs):
        raise ValueError("Expected fast rollover in all runs")
    if parameters(baseline, runs[0]) != parameters(current, runs[1]):
        raise ValueError("Different run settings or audio")
    if not runs[1]["before"]["latency_guard"] or runs[2]["before"]["latency_guard"]:
        raise ValueError("Expected guarded soak and original-scheduler control")
    old, left, before, old_clock = analyze(baseline, "lexical", write=False)
    new, right, after, clock = analyze(current, "lexical")
    if schedule(left) != schedule(right):
        raise ValueError("Non-matching session schedule")
    rounds = matched_rounds(old_clock, clock, labels=("previous", "current"))
    errors = indexed(left, "lane", "ordinal")
    changes = []
    for s in right:
        if s["mode"] == "finish":
            previous = errors[s["lane"], s["ordinal"]]["errors"]
            if s["errors"] != previous:
                changes.append(
                    dict(lane=s["lane"], ordinal=s["ordinal"], delta=s["errors"] - previous)
                )
    fresh = first_previews(after, list(clock.values()))
    original = indexed(before, "lane", "ordinal", "end_ms")
    if set(fresh) != {(lane, ordinal, end + 200) for lane, ordinal, end in original}:
        raise ValueError("Missing matched first previews")
    probe = first_previews(rows(control / "handoffs.csv"), rows(control / "updates.csv"))
    slow = []
    for (lane, ordinal, end), row in fresh.items():
        key = lane, ordinal, end
        h = original[lane, ordinal, end - 200]
        prev = old_clock[key]
        row["previous_ms"] = prev["lag_ms"]
        row["previous_full_ms"] = h["full_ms"]
        if key in probe and abs(probe[key]["due_ms"] - row["due_ms"]) > 0.002:
            raise ValueError("Control clock mismatch")
        if prev["lag_ms"] > 200:
            # Historical traces contain no receive and dispatch timestamps.
            # This remainder is not a measurement of queueing time.
            slow.append(
                dict(
                    **row,
                    old_compute_ms=prev["compute_ms"],
                    old_handoff_ms=h["compute_ms"],
                    old_send_lag_ms=prev["send_lag_ms"],
                    old_unattributed_ms=round(
                        prev["lag_ms"] - prev["compute_ms"] - h["compute_ms"] - prev["send_lag_ms"],
                        3,
                    ),
                    control_ms=probe[key]["lag_ms"] if key in probe else None,
                )
            )
    previews = sorted(fresh.values(), key=lambda row: row["due_ms"])
    stats = dict(
        rounds=rounds,
        max_accounting_error_ms=max(account(r)["residual_ms"] for r in clock.values()),
        previous=old["handoff"]["first_preview"],
        current=stage_stats(previews),
        control=stage_stats(list(probe.values())),
        matched_control=stage_stats([fresh[k] for k in probe]),
        previous_errors=old["overall"]["errors"],
        current_errors=new["overall"]["errors"],
        reference_chars=new["overall"]["chars"],
        changed_sessions=changes,
        changed_cuts=sum(
            original[h["lane"], h["ordinal"], h["end_ms"]]["cut"] != h["cut"] for h in after
        ),
    )
    save(current / "comparison.json", stats)
    write_rows(current / "first_previews.csv", previews)
    write_rows(current / "previous_outliers.csv", slow)
    write_rows(control / "first_previews.csv", list(probe.values()))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.current, args.control)
    print(json.dumps(result, indent=2))
