"""Reduce paced traces to per-utterance and per-character timings, without storing words."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .compare import accuracy, normalize
    from .realtime import DATA, clips
else:
    from compare import accuracy, normalize
    from realtime import DATA, clips

ROOT = Path(__file__).parent / "results" / "realtime"


def percentile(data, q=50):
    return round(float(np.percentile(data, q)), 2) if len(data) else None


def common(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def timeline(rows, onset):
    """Reproduce the visible transcript, including retractions at a sliding handoff."""
    committed = ""
    views = []
    premature = False
    for r in rows:
        display = committed + normalize(r["text"])
        stable = committed + normalize(r["stable"])
        if not display.startswith(stable) or (views and not stable.startswith(views[-1][2])):
            raise ValueError("A committed prefix changed")
        if r["final"]:
            committed = display
        if r["end_ms"] < onset:
            premature |= bool(display)
        else:
            views.append((r["ready_ms"], display, stable))
    if not views or views[-1][2] != committed:
        raise ValueError("Incomplete transcript")
    # Final-prefix agreement must hold through *every* later update.
    prefix = [common(d, committed) for _, d, _ in views]
    never_changes = np.minimum.accumulate(prefix[::-1])[::-1]
    shown = np.maximum.accumulate([len(d) for _, d, _ in views])
    confirmed = [len(s) for _, _, s in views]
    clock = np.array([t for t, _, _ in views])
    positions = np.arange(1, len(committed) + 1)
    times = [
        clock[np.searchsorted(values, positions)] for values in (shown, never_changes, confirmed)
    ]
    return committed, premature, np.stack(times, axis=1)


def summarize_one(name, event_log, reference, voice):
    if not event_log["paced"]:
        raise ValueError("Use wall-clock playback for latency")
    chunk = event_log["config"]["chunk_ms"]
    rows = event_log["rows"]
    start, end = voice if voice else (0, None)
    text, early, times = timeline(rows, start)
    char_times = [
        dict(
            source=name,
            chunk=chunk,
            position=i,
            shown_ms=a,
            settled_ms=b,
            confirmed_ms=c,
            to_settle_ms=round(b - a, 3),
            to_confirm_ms=round(c - a, 3),
        )
        for i, (a, b, c) in enumerate(times, 1)
    ]
    updates = []
    for r in rows:
        s = r["stats"]
        if s is None:
            continue
        updates.append(
            dict(
                source=name,
                chunk=chunk,
                end_ms=r["end_ms"],
                partial_chunk=int(r["end_ms"] % chunk != 0),
                segment=r["segment"],
                queue_ms=round(r["sent_ms"] - r["packet_ms"], 3),
                compute_ms=s["compute_ms"],
                lag_ms=round(r["ready_ms"] - r["end_ms"], 3),
                prefix=s["prefix_tokens"],
                generated=s["generated_tokens"],
                capped=int(s["limit_hit"]),
                audio=s["cached_audio"] + s["encoded_audio"] + s["replayed_audio"],
                replayed=s["replayed_audio"],
                evicted=s["evicted_audio"],
            )
        )
    handoff = sum(
        r["ready_ms"] - r["sent_ms"]
        for r in rows
        if r["stats"] is None and r["final"] and r["packet_ms"] > r["end_ms"]
    )
    result = dict(
        source=name,
        chunk=chunk,
        duration_ms=rows[-1]["end_ms"],
        voice_start_ms=start if voice else None,
        early_text=int(early),
        raw_first_from_start_ms=next(
            (round(r["ready_ms"], 2) for r in rows if normalize(r["text"])), None
        ),
        first_display_ms=round(times[0, 0] - start, 2) if len(text) else None,
        first_settled_ms=round(times[0, 1] - start, 2) if len(text) else None,
        first_confirmed_ms=round(times[0, 2] - start, 2) if len(text) else None,
        last_settled_after_speech_ms=round(times[-1, 1] - end, 2) if len(text) and end else None,
        last_confirmed_after_speech_ms=round(times[-1, 2] - end, 2) if len(text) and end else None,
        first_matches_reference=int(text[:1] == normalize(reference)[:1]) if reference else None,
        chars=len(text),
        errors=accuracy(reference, text)["errors"] if reference else None,
        reference_chars=len(normalize(reference)) if reference else None,
        handoff_ms=round(handoff, 3),
        finish_lag_ms=round(rows[-1]["ready_ms"] - rows[-1]["end_ms"], 2),
    )
    return result, updates, char_times


def aggregate(sources, updates, chars):
    chunk = sources[0]["chunk"]
    duration = sum(s["duration_ms"] for s in sources)
    compute = [u["compute_ms"] for u in updates]
    lag = [u["lag_ms"] for u in updates]
    full = [u for u in updates if not u["partial_chunk"]]
    errors = sum(s["errors"] or 0 for s in sources)
    ref = sum(s["reference_chars"] or 0 for s in sources)
    metrics = dict(
        chunk=chunk,
        streams=len(sources),
        updates=len(updates),
        duration_s=duration / 1000,
        rtf=round((sum(compute) + sum(s["handoff_ms"] for s in sources)) / duration, 4),
        above_budget=sum(t > chunk for t in lag),
        full_updates=len(full),
        full_above_budget=sum(u["lag_ms"] > chunk for u in full),
        full_lag_p95_ms=percentile([u["lag_ms"] for u in full], 95),
        full_max_queue_ms=max((u["queue_ms"] for u in full), default=None),
        full_max_lag_ms=max((u["lag_ms"] for u in full), default=None),
        max_lag_ms=max(lag),
        max_queue_ms=max(u["queue_ms"] for u in updates),
        capped=sum(u["capped"] for u in updates),
        max_audio_tokens=max(u["audio"] for u in updates),
        first_matching=sum(s["first_matches_reference"] or 0 for s in sources) if ref else None,
        early_text=sum(s["early_text"] for s in sources) if ref else None,
        errors=errors if ref else None,
        ref_chars=ref or None,
        cer=round(100 * errors / ref, 3) if ref else None,
        chars=len(chars),
        revised_positions=sum(int(c["to_settle_ms"] > 0) for c in chars),
    )
    matches = [s["first_settled_ms"] for s in sources if s["first_matches_reference"]]
    metrics["matching_first_ms_p50"] = percentile(matches)
    metrics["matching_first_ms_p95"] = percentile(matches, 95)
    for group, fields in [
        (
            sources,
            [
                "raw_first_from_start_ms",
                "first_display_ms",
                "first_settled_ms",
                "first_confirmed_ms",
                "last_settled_after_speech_ms",
                "last_confirmed_after_speech_ms",
                "finish_lag_ms",
            ],
        ),
        (updates, ["compute_ms", "lag_ms", "queue_ms"]),
        (chars, ["to_settle_ms", "to_confirm_ms"]),
    ]:
        for key in fields:
            values = [r[key] for r in group if r[key] is not None]
            for q in (50, 95):
                metrics[f"{key}_p{q}"] = percentile(values, q)
    return metrics


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="fixed")
    parser.add_argument("--inputs", nargs="+", default=["clips", "lecture"])
    parser.add_argument("--chunks", type=int, nargs="+", default=[200, 500, 1000])
    args = parser.parse_args()
    directory = ROOT / args.tag
    directory.mkdir(parents=True, exist_ok=True)
    with (ROOT / "speech.csv").open() as f:
        voice = {
            r["source"]: (float(r["voice_start_ms"]), float(r["voice_end_ms"]))
            for r in csv.DictReader(f)
        }
    for group in args.inputs:
        if group == "clips":
            refs = {name: ref for name, _, ref in clips()}
        else:
            txt = DATA / f"{group}.txt"
            refs = {group: txt.read_text(encoding="utf-8") if txt.exists() else None}
        sources, updates, chars, summary = [], [], [], []
        for chunk in args.chunks:
            calls, steps, letters = [], [], []
            for name, ref in refs.items():
                path = DATA / "timing" / args.tag / f"{name}-{chunk}.json"
                trace = json.loads(path.read_text(encoding="utf-8"))
                a, b, c = summarize_one(name, trace, ref, voice.get(name))
                calls.append(a)
                steps.extend(b)
                letters.extend(c)
            summary.append(aggregate(calls, steps, letters))
            sources.extend(calls)
            updates.extend(steps)
            chars.extend(letters)
        for label, rows in [("sources", sources), ("updates", updates), ("characters", chars)]:
            write_csv(directory / f"{group}-{label}.csv", rows)
        (directory / f"{group}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(group, [(r["chunk"], r["rtf"], r["cer"], r["lag_ms_p95"]) for r in summary])


if __name__ == "__main__":
    main()
