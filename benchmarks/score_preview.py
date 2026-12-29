"""Check 200 ms deadlines and first-character delays inside continuous 1 s commit runs."""

import argparse
import csv
import json
from itertools import groupby

if __package__:
    from .compare import distance, normalize
    from .edges import align_with_matches
    from .realtime import audio, clips
    from .score_commit import TRACES, read
    from .score_realtime import ROOT, aggregate, percentile, summarize_one, write_csv
else:
    from compare import distance, normalize
    from edges import align_with_matches
    from realtime import audio, clips
    from score_commit import TRACES, read
    from score_realtime import ROOT, aggregate, percentile, summarize_one, write_csv


def validate_clock(log, duration):
    if not log["paced"]:
        raise ValueError("Only paced runs can provide latency")
    chunk = log["config"]["chunk_ms"]
    commit = log["config"].get("commit_ms") or chunk
    end = 0
    stable = ""
    for r in log["rows"]:
        if r["stats"]:
            end = min(end + chunk, duration)
            if (
                r["end_ms"] != end
                or r["packet_ms"] != end
                or not end <= r["sent_ms"] <= r["ready_ms"]
            ):
                raise ValueError("Missing or premature audio update")
            if not r["final"] and end % commit and r["stable"] != stable:
                raise ValueError("Preview changed the committed text")
        stable = "" if r["final"] else r["stable"]
    if end != duration or log["rows"][-1]["end_ms"] != duration:
        raise ValueError("Incomplete playback")


def deadlines(updates):
    """Exclude partial tail packets. Count streaks within a single playback."""
    full = [u for u in updates if not u["partial_chunk"]]
    late = [u["lag_ms"] > u["chunk"] for u in full]
    runs = [len(list(items)) for missed, items in groupby(late) if missed]
    gaps = [
        b["end_ms"] + b["lag_ms"] - a["end_ms"] - a["lag_ms"]
        for a, b in zip(full, full[1:], strict=False)
    ]
    return dict(
        updates=len(full),
        late=sum(late),
        max_consecutive_late=max(runs, default=0),
        lag_p50_ms=percentile([u["lag_ms"] for u in full]),
        lag_p95_ms=percentile([u["lag_ms"] for u in full], 95),
        lag_p99_ms=percentile([u["lag_ms"] for u in full], 99),
        lag_max_ms=max(u["lag_ms"] for u in full),
        queue_max_ms=max(u["queue_ms"] for u in full),
        gap_max_ms=round(max(gaps), 2) if gaps else None,
        replay_updates=sum(u["replayed"] > 0 for u in full),
        replay_late=sum(u["replayed"] > 0 and u["lag_ms"] > u["chunk"] for u in full),
    )


def utterances(source):
    path = ROOT / ("speech.csv" if source == "fleurs" else f"speech-{source}.csv")
    with path.open() as f:
        vad = {r["source"]: r for r in csv.DictReader(f)}
    offset = 0
    for name, samples, ref in clips(source):
        if float(vad[name]["duration_ms"]) != len(samples) / 16:
            raise ValueError("VAD and clip durations differ")
        yield name, offset + float(vad[name]["voice_start_ms"]), normalize(ref)
        offset += len(samples) / 16


def measure_onsets(source, parts, hyp, chars, rows):
    """Time the exact reference-initial character, never a later substitute."""
    ref = "".join(t for _, _, t in parts)
    _, _, matches = align_with_matches(ref, hyp)
    consumed = {r["ready_ms"]: r["end_ms"] for r in rows}
    offset = 0
    result = []
    for i, (name, onset, text) in enumerate(parts):
        position = matches.get(offset)
        status, settled, confirmed = "mismatch", None, None
        if position is not None:
            item = chars[position]
            if consumed[item["settled_ms"]] < onset:
                status = "before_voice"
            else:
                status = "matched"
                settled = round(item["settled_ms"] - onset, 2)
                confirmed = round(item["confirmed_ms"] - onset, 2)
        result.append(
            dict(
                source=source,
                clip=name,
                stream_start=int(i == 0),
                onset_ms=onset,
                status=status,
                first_settled_ms=settled,
                first_confirmed_ms=confirmed,
            )
        )
        offset += len(text)
    return result


def score_long(source, directory):
    path = directory / f"{source}-200.json"
    hyp, _, duration, _ = read(path, "split200")
    log = json.loads(path.read_text(encoding="utf-8"))
    validate_clock(log, len(audio(source)) / 16)
    parts = [] if source == "lecture" else list(utterances(source))
    ref = "".join(t for _, _, t in parts) or None
    info, updates, chars = summarize_one(source, log, ref, None)
    metrics = aggregate([info], updates, chars)
    if metrics["max_audio_tokens"] > 312:
        raise ValueError("Exceeded the audio context budget")
    full = [u for u in updates if not u["partial_chunk"]]
    ticks = [u["lag_ms"] for u in full if u["end_ms"] % 1000 == 0]
    onsets, edits = [], None
    if parts:
        onsets = measure_onsets(source, parts, hyp, chars, log["rows"])
        old = read(TRACES / "commit" / f"{source}-base1000.json", "base1000")
        if old[2] != duration:
            raise ValueError("The 1 s baseline used a different recording length")
        edits = distance(old[0], hyp)
    summary = dict(
        source=source,
        duration_s=duration / 1000,
        errors=info["errors"],
        reference=info["reference_chars"],
        cer=metrics["cer"],
        edits_vs_1000=edits,
        rtf=metrics["rtf"],
        finish_lag_ms=info["finish_lag_ms"],
        max_audio=metrics["max_audio_tokens"],
        first_30s_p95_ms=percentile([u["lag_ms"] for u in full[:150]], 95),
        last_30s_p95_ms=percentile([u["lag_ms"] for u in full[-150:]], 95),
        one_second_ticks=len(ticks),
        tick_p95_ms=percentile(ticks, 95),
        tick_max_ms=max(ticks),
        **deadlines(updates),
    )
    return summary, updates, onsets


def first_preview(directory):
    """Compare the first nonempty post-onset prediction with the reference initial."""
    with (ROOT / "speech.csv").open() as f:
        starts = {r["source"]: float(r["voice_start_ms"]) for r in csv.DictReader(f)}
    rows = []
    for name, samples, ref in clips():
        baseline = read(TRACES / "fixed" / f"{name}-1000.json", "base1000")[0]
        initial = normalize(ref)[0]
        for chunk, folder, policy in (
            (200, directory, "split200"),
            (500, TRACES / "cadence", "split500"),
            (1000, TRACES / "fixed", "base1000"),
        ):
            path = folder / f"{name}-{chunk}.json"
            log = json.loads(path.read_text())
            validate_clock(log, len(samples) / 16)
            final = read(path, policy)[0]
            visible = [
                r for r in log["rows"] if r["end_ms"] >= starts[name] and normalize(r["text"])
            ]
            first = normalize(visible[0]["text"]) if visible else ""
            rows.append(
                dict(
                    clip=name,
                    chunk=chunk,
                    first_display_correct=int(first.startswith(initial)),
                    final_initial_correct=int(final.startswith(initial)),
                    edits_vs_1000=distance(baseline, final),
                )
            )
    return rows


def lecture_comparison(directory):
    """Pair the same 450 full updates with the earlier 90 s lecture playback."""
    rows = []
    duration = 90_000
    for folder, policy, interval in (
        (TRACES / "fixed", "base200", 200),
        (directory, "split200", 1000),
    ):
        path = folder / "lecture-200.json"
        read(path, policy)
        log = json.loads(path.read_text())
        validate_clock(log, log["rows"][-1]["end_ms"])
        steps = [r for r in log["rows"] if r["stats"] and r["end_ms"] <= duration]
        if len(steps) != duration // 200:
            raise ValueError("Incomplete lecture excerpt")
        lags = [r["ready_ms"] - r["end_ms"] for r in steps]
        compute = sum(r["stats"]["compute_ms"] for r in steps)
        handoff = sum(
            r["ready_ms"] - r["sent_ms"]
            for r in log["rows"]
            if not r["stats"] and r["packet_ms"] > r["end_ms"] and r["packet_ms"] <= duration
        )
        rows.append(
            dict(
                commit_ms=interval,
                updates=len(steps),
                generated=sum(r["stats"]["generated_tokens"] for r in steps),
                rtf=round((compute + handoff) / duration, 4),
                p95_ms=percentile(lags, 95),
                late=sum(t > 200 for t in lags),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="preview200")
    args = parser.parse_args()
    directory = TRACES / args.tag
    out = ROOT / args.tag
    out.mkdir(exist_ok=True, parents=True)
    runs, steps, onsets = [], [], []
    for source in ("fleurs", "fleurs2", "lecture"):
        row, updates, starts = score_long(source, directory)
        print(source, row)
        runs.append(row)
        steps.extend(updates)
        onsets.extend(starts)
    write_csv(out / "continuous.csv", runs)
    write_csv(out / "continuous-updates.csv", steps)
    write_csv(out / "onsets.csv", onsets)
    write_csv(out / "lecture-90s.csv", lecture_comparison(directory))

    # Keep the paired short-clip result separate from the continuous streams.
    short = first_preview(directory)
    write_csv(out / "initials.csv", short)

    full = [u for u in steps if not u["partial_chunk"]]
    errors = sum(r["errors"] or 0 for r in runs)
    reference = sum(r["reference"] or 0 for r in runs)
    summary = dict(
        errors=errors,
        reference=reference,
        cer=round(100 * errors / reference, 3),
        edits_vs_1000=sum(r["edits_vs_1000"] or 0 for r in runs),
        independent_edits_vs_1000=sum(r["edits_vs_1000"] for r in short if r["chunk"] == 200),
        full_updates=len(full),
        late=sum(r["late"] for r in runs),
        lag_p95_ms=percentile([u["lag_ms"] for u in full], 95),
        max_streak=max(r["max_consecutive_late"] for r in runs),
    )
    for name, samples in (
        ("all", onsets),
        ("resumed", [r for r in onsets if not r["stream_start"]]),
    ):
        valid = [r for r in samples if r["status"] == "matched"]
        summary[name] = dict(total=len(samples), matched=len(valid))
        for field in ("first_settled_ms", "first_confirmed_ms"):
            for p in (50, 95):
                summary[name][f"{field}_p{p}"] = percentile([r[field] for r in valid], p)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
