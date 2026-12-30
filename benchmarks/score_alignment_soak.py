"""Audit matched schedules and join client latencies to *observed* decoder handoffs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .score_soak import pct, report, rows, timing
from .soak import save, write_rows

POLICIES = ("lexical", "attention")


def indexed(records, *fields):
    result = {tuple(r[k] for k in fields): r for r in records}
    if len(records) != len(result):
        raise ValueError(f"Duplicate records by {fields}")
    return result


def handoff_metrics(records, updates):
    timeline = indexed(updates, "session", "end_ms")
    indexed(records, "lane", "ordinal", "end_ms")
    first, full, following = [], [], []
    samples = []
    for h in records:
        sid, end = h["session"], h["end_ms"]
        if h["kept"] != 2 or end != 24000 + 16000 * h["segment"]:
            raise ValueError("Handoff does not match the fixed 24/8 second policy")
        before = timeline[sid, end]
        if before["lane"] != h["lane"]:
            raise ValueError("Handoff assigned to another lane")
        full.append(before)
        # A stream may exit before the first complete preview or confirmation.
        preview = timeline.get((sid, end + 200))
        confirm = timeline.get((sid, end + 1000))
        if preview:
            first.append(preview)
        if confirm:
            following.append(confirm)
        samples.append(
            dict(
                **h,
                due_ms=before["due_ms"],
                full_ms=before["lag_ms"],
                preview_ms=preview["lag_ms"] if preview else None,
                confirm_ms=confirm["lag_ms"] if confirm else None,
            )
        )
    times = [x["compute_ms"] for x in samples]
    shifts = [h["cut"] - h["lexical_cut"] for h in samples if "lexical_cut" in h]
    return dict(
        count=len(records),
        p50_ms=pct(times, 50),
        p95_ms=pct(times, 95),
        max_ms=pct(times, 100),
        reasons=dict(Counter(h["reason"] for h in samples)),
        cached=sum(h["cached"] for h in samples),
        moved=sum(s != 0 for s in shifts),
        shifts=dict(Counter(shifts)),
        last_full_round=timing(full),
        first_preview=timing(first),
        next_confirmation=timing(following),
    ), samples


def analyze(folder, policy, *, write=True):
    run = json.loads((folder / "run.json").read_text())
    sessions = rows(folder / "sessions.csv")
    updates = rows(folder / "updates.csv")
    memory = rows(folder / "memory.csv")
    stats = report(run, sessions, updates, memory)
    if run["before"]["text_alignment"] != policy or not run.get("fixed_clock"):
        raise ValueError("Expected a fixed-clock paired run")
    records = rows(folder / "handoffs.csv")
    contexts = {s["session"]: s for s in sessions}
    for h in records:
        session = contexts[h["session"]]
        if (session["lane"], session["ordinal"]) != (h["lane"], h["ordinal"]):
            raise ValueError("Inconsistent stream metadata")
        if policy == "attention" and (h.get("audio_cut") != 208 or "lexical_cut" not in h):
            raise ValueError("Missing alignment or unexpected audio boundary")
        if policy == "lexical" and h["reason"] != "lexical":
            raise ValueError("Unexpected baseline alignment")
    stats["handoff"], samples = handoff_metrics(records, updates)
    if stats["handoff"]["first_preview"] != stats["first_preview_after_rollover"]:
        raise ValueError("Measured and expected first previews disagree")
    stats["compute_p95_ms"] = pct([u["compute_ms"] for u in updates], 95)
    stats["after_send_p95_ms"] = pct([u["lag_ms"] - u["send_lag_ms"] for u in updates], 95)
    stats["late_starts"] = sum(s["ready_ms"] > s["scheduled_ms"] for s in sessions)
    stats["max_send_lag_ms"] = max(s["max_send_lag_ms"] for s in sessions)
    for i, row in enumerate(stats["minutes"]):
        segment = [h for h in samples if i * 60000 <= h["due_ms"] < (i + 1) * 60000]
        row["handoffs"] = len(segment)
        row["handoff_p95_ms"] = pct([h["compute_ms"] for h in segment], 95)
        row["first_preview_p95_ms"] = pct(
            [h["preview_ms"] for h in segment if h["preview_ms"] is not None], 95
        )
    if write:
        save(folder / "summary.json", stats)
        write_rows(folder / "minutes.csv", stats["minutes"])
    clock = {(u["lane"], contexts[u["session"]]["ordinal"], u["end_ms"]): u for u in updates}
    return stats, sessions, samples, clock


def schedule(sessions):
    return {
        (s["lane"], s["ordinal"]): (s["mode"], s["audio_ms"], s["scheduled_ms"], s.get("chars"))
        for s in sessions
    }


def matched_rounds(left, right, *, labels=POLICIES):
    shared = left.keys() & right.keys()
    if any(abs(left[k]["due_ms"] - right[k]["due_ms"]) > 0.002 for k in shared):
        raise ValueError("Mismatched audio clocks")
    result = dict(matched=len(shared))
    for label, clock in zip(labels, (left, right), strict=True):
        result[f"{label}_only"] = len(clock) - len(shared)
        result[f"{label}_p95_ms"] = pct([clock[k]["lag_ms"] for k in shared], 95)
    result["median_delta_ms"] = pct([right[k]["lag_ms"] - left[k]["lag_ms"] for k in shared], 50)
    return result


def parameters(folder, run):
    """Match the replay plan, hardware path and all shared recognition settings."""
    fields = (
        "backend",
        "mlx_prepacked",
        "language",
        "chunk_ms",
        "commit_ms",
        "rollback_tokens",
        "draft_tokens",
        "preview_cache",
        "fusion_rounds",
        "sentence_guard",
        "zh_numbers",
        "max_batch_size",
        "batch_wait_ms",
    )
    return (
        run["seed"],
        run["seconds"],
        run["interval_s"],
        json.loads((folder / "plan.json").read_text()),
        [run["before"][k] for k in fields],
    )


def compare(root):
    schedules, stats, handoffs, params, clocks = [], {}, {}, [], {}
    for policy in POLICIES:
        folder = root / policy
        stats[policy], sessions, samples, clocks[policy] = analyze(folder, policy)
        handoffs[policy] = indexed(samples, "lane", "ordinal", "end_ms")
        schedules.append(schedule(sessions))
        run = json.loads((folder / "run.json").read_text())
        params.append(parameters(folder, run))
    if params[0] != params[1] or schedules[0] != schedules[1]:
        raise ValueError("Non-matching configurations, schedules or audio")
    pairs = indexed(rows(root / "paired.csv"), "lane", "ordinal")
    clean = {k: v[3] for k, v in schedules[0].items() if v[0] == "finish"}
    if {k: x["chars"] for k, x in pairs.items()} != clean:
        raise ValueError("Missing or mismatched reference lengths")
    # For deliberate cancellation, a final result may not reach the client.
    left, right = handoffs.values()
    shared = left.keys() & right.keys()
    results = []
    for key in sorted(shared, key=lambda k: left[k]["due_ms"]):
        a, b = left[key], right[key]
        if abs(a["due_ms"] - b["due_ms"]) > 0.002:
            raise ValueError("Mismatched window clocks")
        result = {k: a[k] for k in ("lane", "ordinal", "end_ms", "due_ms")}
        for k in ("compute_ms", "full_ms", "preview_ms", "confirm_ms"):
            result[f"lexical_{k}"], result[f"attention_{k}"] = a[k], b[k]
        result.update(shift=b["cut"] - b["lexical_cut"], reason=b["reason"], cached=b["cached"])
        results.append(result)
    moved = {k[:2] for k, h in right.items() if h["cut"] != h["lexical_cut"]} & pairs.keys()
    paired = dict(
        sessions=len(pairs),
        changed=sum(p["edits"] > 0 for p in pairs.values()),
        edits=sum(p["edits"] for p in pairs.values()),
        moved_sessions=len(moved),
        moved_chars=sum(pairs[k]["chars"] for k in moved),
        moved_edits=sum(pairs[k]["edits"] for k in moved),
        handoffs=len(shared),
        unmatched_handoffs=len(left.keys() ^ right.keys()),
        rounds=matched_rounds(clocks["lexical"], clocks["attention"]),
    )
    write_rows(root / "handoffs.csv", results)
    save(root / "paired_summary.json", paired)
    return paired, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(compare(parser.parse_args().out)[0])
