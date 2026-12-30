"""Compare the same WebSocket schedule with and without fast rollover."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .score_alignment_soak import analyze, indexed, matched_rounds, parameters, schedule
from .score_soak import pct, timing
from .soak import save, write_rows


def paired_previews(before, after):
    keys = ("lane", "ordinal", "end_ms")
    left, right = indexed(before, *keys), indexed(after, *keys)
    if left.keys() != right.keys() or not left:
        raise ValueError("Different handoff positions")
    pairs = []
    for key in sorted(left, key=lambda k: left[k]["due_ms"]):
        a, b = left[key], right[key]
        if abs(a["due_ms"] - b["due_ms"]) > 0.002:
            raise ValueError("Different capture times")
        if a["preview_ms"] is None or b["preview_ms"] is None:
            raise ValueError("Missing first preview")
        pairs.append(
            dict(
                lane=b["lane"],
                ordinal=b["ordinal"],
                handoff_end_ms=b["end_ms"],
                preview_end_ms=b["end_ms"] + 200,
                due_ms=round(b["due_ms"] + 200, 3),
                prepared_audio=b["prepared_audio"],
                baseline_ms=a["preview_ms"],
                fast_ms=b["preview_ms"],
                delta_ms=round(b["preview_ms"] - a["preview_ms"], 3),
                cut_delta=b["cut"] - a["cut"],
            )
        )
    return pairs


def preview_summary(pairs):
    def metrics(field):
        return timing([dict(lag_ms=r[field]) for r in pairs])

    return dict(
        prepared_audio_histogram=dict(Counter(r["prepared_audio"] for r in pairs)),
        changed_cuts=sum(r["cut_delta"] != 0 for r in pairs),
        faster=sum(r["delta_ms"] < 0 for r in pairs),
        median_delta_ms=pct([r["delta_ms"] for r in pairs], 50),
        baseline=metrics("baseline_ms"),
        fast=metrics("fast_ms"),
    )


def compare(baseline, fast):
    runs = [json.loads((folder / "run.json").read_text()) for folder in (baseline, fast)]
    policy = runs[0]["before"]["text_alignment"]
    if [r["before"].get("fast_rollover", False) for r in runs] != [False, True]:
        raise ValueError("Expected baseline followed by fast rollover")
    if parameters(baseline, runs[0]) != parameters(fast, runs[1]):
        raise ValueError("Different run settings or audio")
    old, old_sessions, old_h, old_clock = analyze(baseline, policy, write=False)
    new, new_sessions, new_h, new_clock = analyze(fast, policy)
    if schedule(old_sessions) != schedule(new_sessions):
        raise ValueError("Session schedule or reference mismatch")
    paired = paired_previews(old_h, new_h)
    # Stream.compute_ms starts on the worker. The difference from lag_ms also
    # includes packet timing, waiting to enter the worker, handoff and transport.
    for p in paired:
        key = p["lane"], p["ordinal"], p["preview_end_ms"]
        for label, clock in (("baseline", old_clock), ("fast", new_clock)):
            update = clock[key]
            if abs(update["due_ms"] - p["due_ms"]) > 0.002:
                raise ValueError("First preview does not follow the full window by 200 ms")
            p[f"{label}_compute_ms"] = update["compute_ms"]
            p[f"{label}_send_lag_ms"] = update["send_lag_ms"]
    previous = indexed(old_sessions, "lane", "ordinal")
    changes = []
    for s in new_sessions:
        if s["mode"] != "finish":
            continue
        key = s["lane"], s["ordinal"]
        diff = s["errors"] - previous[key]["errors"]
        if diff:
            changes.append(dict(lane=key[0], ordinal=key[1], delta=diff))
    rounds = matched_rounds(old_clock, new_clock, labels=("baseline", "fast"))
    midpoint = runs[1]["seconds"] * 500
    result = dict(
        alignment=policy,
        rounds=rounds,
        reference_chars=new["overall"]["chars"],
        baseline_errors=old["overall"]["errors"],
        fast_errors=new["overall"]["errors"],
        sessions_with_changed_error_count=changes,
        preparation_failures=runs[1]["after"]["preparation_failures"],
        **preview_summary(paired),
        halves=[
            preview_summary([r for r in paired if r["due_ms"] < midpoint]),
            preview_summary([r for r in paired if r["due_ms"] >= midpoint]),
        ],
    )
    write_rows(fast / "paired_previews.csv", paired)
    save(fast / "comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("fast", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.fast), indent=2))
