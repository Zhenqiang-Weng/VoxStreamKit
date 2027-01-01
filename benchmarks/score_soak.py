"""Summarize a four-lane run from timing, memory and session metadata only."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "results" / "m4-soak"


def rows(path):
    def parse(text):
        if text in ("finish", "cancel", "disconnect"):
            return text
        if text in ("True", "False"):
            return text == "True"
        try:
            # Sub-microsecond residuals can be serialized as "3e-05".
            return float(text) if "." in text or "e" in text.lower() else int(text)
        except ValueError:
            return text

    with path.open() as f:
        return [{k: parse(v) for k, v in row.items() if v} for row in csv.DictReader(f)]


def pct(values, q):
    return round(float(np.percentile(values, q)), 2) if values else None


def timing(updates):
    lags = [u["lag_ms"] for u in updates]
    late = sum(t > 200 for t in lags)
    return dict(
        updates=len(lags),
        p50_ms=pct(lags, 50),
        p95_ms=pct(lags, 95),
        p99_ms=pct(lags, 99),
        max_ms=pct(lags, 100),
        late=late,
        late_pct=round(late * 100 / len(lags), 3) if lags else None,
    )


def quality(completed):
    chars = sum(s["chars"] for s in completed)
    errors = sum(s["errors"] for s in completed)
    return dict(
        scored=len(completed),
        chars=chars,
        errors=errors,
        cer_pct=round(100 * errors / chars, 3) if chars else None,
    )


def concurrency(sessions, duration_ms):
    # Measure time transmitting PCM, leaving out handshakes and draining.
    edges = [(0, 0), (duration_ms, 0)]
    previous = {}
    gaps = []
    for s in sorted(sessions, key=lambda x: x["start_ms"]):
        start, stop = s["start_ms"], s["stop_ms"]
        if stop < start:
            raise ValueError("Negative stream length")
        edges.extend(((min(start, duration_ms), 1), (min(stop, duration_ms), -1)))
        lane = s["lane"]
        if lane in previous:
            prev = previous[lane]
            if start < prev["closed_ms"]:
                raise ValueError("Two live sessions in one slot")
            gaps.append(dict(start=start, gap=start - prev["stop_ms"], mode=prev["mode"]))
        previous[lane] = s
    live, last = 0, 0
    occupied = Counter()
    for at, delta in sorted(edges):
        occupied[live] += at - last
        live += delta
        last = at
    return {str(k): round(v / 1000, 3) for k, v in sorted(occupied.items()) if v > 0}, gaps


def turnover(sessions, updates, gaps):
    # DEFAULT_CONFIG rolls at 24 s, then every 16 s with 8 s of overlap.
    # Cross-check the inferred boundaries against each completed segment count.
    boundaries = {}
    for s in sessions:
        cuts = range(24000, math.ceil(s["audio_ms"]), 16000)
        if s["mode"] == "finish" and s["segments"] != 1 + len(cuts):
            raise ValueError("Unexpected segment schedule, expected 24 s with 8 s overlap")
        boundaries[s["session"]] = cuts
    starts = {g["start"] for g in gaps}
    joining = {s["session"] for s in sessions if s["ordinal"] > 0}
    cuts = [u["due_ms"] for u in updates if u["end_ms"] in boundaries[u["session"]]]
    first = [u for u in updates if u["end_ms"] - 200 in boundaries[u["session"]]]
    near, rest = [], []
    after_cut, away_from_cut = [], []
    full = []
    for u in updates:
        at = u["due_ms"]
        if sum(s["start_ms"] <= at <= s["stop_ms"] for s in sessions) == 4:
            full.append(u)
        (near if any(0 <= at - t < 1000 for t in starts) else rest).append(u)
        (after_cut if any(0 <= at - t < 1000 for t in cuts) else away_from_cut).append(u)
    return dict(
        four_input=timing(full),
        around_replacement=timing(near),
        away_from_replacement=timing(rest),
        new_session_first_second=timing(
            [u for u in updates if u["session"] in joining and u["end_ms"] <= 1000]
        ),
        first_preview_after_rollover=timing(first),
        around_rollover=timing(after_cut),
        away_from_rollover=timing(away_from_cut),
    )


def delta(before, after, key):
    return {
        k: n - before[key].get(k, 0) for k, n in after[key].items() if n > before[key].get(k, 0)
    }


def report(run, sessions, updates, samples):
    before, after = run["before"], run["after"]
    duration = run["seconds"] * 1000
    if len(samples) != int(run["seconds"] / run["interval_s"]) + 1:
        raise ValueError("Incomplete memory capture")
    if after["active_sessions"] or not all(s["ok"] for s in sessions):
        raise ValueError("Failed sessions, inspect sessions.csv")
    complete = [s for s in sessions if s["mode"] == "finish"]
    actual = Counter(u["session"] for u in updates)
    ids = {s["session"] for s in sessions}
    if len(ids) != len(sessions) or not ids.issuperset(actual):
        raise ValueError("Unknown or duplicate session")
    for s in sessions:
        if s["steps"] != actual[s["session"]] or s["steps"] > s["expected"]:
            raise ValueError("Update count mismatch")
    if any(s["steps"] != s["expected"] for s in complete):
        raise ValueError("Missing result for completed session")
    if any(s["half"] != 1 + (s["stop_ms"] >= duration / 2) for s in complete):
        raise ValueError("Completed case outside its planned half")
    paired = [s for s in complete if "paired_edits" in s]
    if len(paired) * 2 != len(complete) or any(
        (s["half"] == 2) != ("paired_edits" in s) for s in complete
    ):
        raise ValueError("Unmatched completed sessions")

    def interval(a, b):
        group = [u for u in updates if a <= u["due_ms"] < b]
        memory = [s for s in samples if a <= s["t_ms"] < b]
        foot = [s["footprint_mib"] for s in memory]
        rss = [s["rss_mib"] for s in memory]
        return dict(
            **timing(group),
            preview_p95_ms=pct([u["lag_ms"] for u in group if not u["confirm"]], 95),
            confirm_p95_ms=pct([u["lag_ms"] for u in group if u["confirm"]], 95),
            send_p99_ms=pct([u["send_lag_ms"] for u in group], 99),
            footprint_avg_mib=round(float(np.mean(foot)), 2),
            footprint_peak_mib=max(foot),
            rss_avg_mib=round(float(np.mean(rss)), 2),
            rss_peak_mib=max(rss),
            opened=sum(a <= s["start_ms"] < b for s in sessions),
            **quality([s for s in complete if a <= s["stop_ms"] < b]),
        )

    minutes = [
        dict(minute=i + 1, **interval(i * 60000, (i + 1) * 60000))
        for i in range(run["seconds"] // 60)
    ]
    halves = [interval(0, duration / 2), interval(duration / 2, duration)]
    occupied, gaps = concurrency(sessions, duration)
    total_audio = sum(s["audio_ms"] for s in sessions)
    finish_lag = [s["finish_lag_ms"] for s in complete]
    longest = streak = 0
    last = {}
    for u in updates:
        sid = u["session"]
        streak = last.get(sid, 0) + 1 if u["lag_ms"] > 200 else 0
        longest = max(longest, streak)
        last[sid] = streak
    return dict(
        overall=interval(0, duration),
        preview=timing([u for u in updates if not u["confirm"]]),
        confirm=timing([u for u in updates if u["confirm"]]),
        lanes=[
            dict(
                lane=lane,
                **timing([u for u in updates if u["lane"] == lane]),
                **quality([s for s in complete if s["lane"] == lane]),
            )
            for lane in sorted({s["lane"] for s in sessions})
        ],
        minutes=minutes,
        halves=halves,
        sessions=len(sessions),
        modes=dict(Counter(s["mode"] for s in sessions)),
        audio_s=round(total_audio / 1000, 3),
        scored_audio_s=round(sum(s["audio_ms"] for s in complete) / 1000, 3),
        longest_audio_s=max(s["audio_ms"] for s in sessions) / 1000,
        occupancy_s=occupied,
        four_input_pct=round(occupied.get("4", 0) * 100 / run["seconds"], 3),
        replacements=len(gaps),
        replacement_p95_ms=pct([g["gap"] for g in gaps], 95),
        replacement_max_ms=pct([g["gap"] for g in gaps], 100),
        **turnover(sessions, updates, gaps),
        finish_p95_ms=pct(finish_lag, 95),
        finish_max_ms=pct(finish_lag, 100),
        longest_late_streak=longest,
        unreturned_at_exit=sum(s["expected"] - s["steps"] for s in sessions),
        capped=sum(s["capped"] for s in sessions),
        paired_sessions=len(paired),
        paired_changed=sum(s["paired_edits"] > 0 for s in paired),
        paired_edits=sum(s["paired_edits"] for s in paired),
        footprint_before_mib=run["idle"]["footprint_mib"],
        footprint_after_mib=run["idle_after_5s"]["footprint_mib"],
        footprint_peak_mib=max(s["footprint_mib"] for s in samples),
        rss_peak_mib=max(s["rss_mib"] for s in samples),
        samples=len(samples),
        max_sample_gap_ms=round(float(np.diff([s["t_ms"] for s in samples]).max()), 2),
        active_counts=dict(Counter(s["active"] for s in samples if "active" in s)),
        active_after=after["active_sessions"],
        forward_batches=delta(before, after, "forward_batches"),
        encoder_batches=delta(before, after, "encoder_batches"),
        mixed_batches=after["mixed_prefill_decode_batches"]
        - before["mixed_prefill_decode_batches"],
        priority_steps=after["priority_steps"] - before["priority_steps"],
    )


def main(out):
    run = json.loads((out / "run.json").read_text())
    stats = report(
        run, rows(out / "sessions.csv"), rows(out / "updates.csv"), rows(out / "memory.csv")
    )
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (out / "minutes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stats["minutes"][0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(stats["minutes"])
    print(json.dumps({k: v for k, v in stats.items() if k != "minutes"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
