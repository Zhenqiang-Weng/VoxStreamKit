"""Compare consecutive browser replays, including playback across target changes."""

import argparse
import csv
import json
from itertools import pairwise
from pathlib import Path

from benchmarks.compare import accuracy
from benchmarks.score_tts import coverage, save_rows, score, stats, verify_input
from benchmarks.score_tts_questions import body_timings, question_rows


def audio_clock(blocks):
    """Use the rendering clock to distinguish a real gap from a late JS callback."""
    if not blocks or "audioEnd" not in blocks[0]:
        return {}
    gaps = []
    overlaps = 0
    for a, b in pairwise(blocks):
        dt = 1000 * (b["audioEnd"] - b["frames"] / b["rate"] - a["audioEnd"])
        # Check the entire schedule, including boundaries between languages.
        # A cancelled future node can show up here and under early_ended.
        if dt < -0.1:
            overlaps += 1
        if a["source"] == b["source"] and dt > 20:
            gaps.append((a["source"], dt))
    return {
        "nodes": len(blocks),
        "scheduled_overlaps": overlaps,
        "missing_ended": sum("endedClock" not in b for b in blocks),
        "early_ended": sum(
            b["endedClock"] + 0.02 < b["audioEnd"] for b in blocks if "endedClock" in b
        ),
        "opening_gaps": sum(source == blocks[0]["source"] for source, _ in gaps),
        "gaps": len(gaps),
        "largest_gap_ms": round(max((dt for _, dt in gaps), default=0), 2),
    }


def handovers(run, rows):
    """Report the outgoing and incoming audio separately for each target change."""
    for i, event in enumerate(run["switches"]):
        at = event["at"] - run["start"]
        limit = (
            run["switches"][i + 1]["at"] - run["start"]
            if i + 1 < len(run["switches"])
            else float("inf")
        )
        old = next(
            (
                row
                for row in rows
                if int(row["source_start"]) == event.get("keep") and float(row["commit_ms"]) < at
            ),
            None,
        )
        new = next(
            (
                row
                for row in rows
                if row["language"] == event["target"]
                and row["started_playback"] == "1"
                and at <= float(row["commit_ms"]) < limit
            ),
            None,
        )
        yield dict(
            at_ms=event["end"],
            target=event["target"],
            retained=event.get("keep"),
            retained_complete=int(old["played_fully"]) if old else None,
            remaining_ms=round(float(old["scheduled_end_ms"]) - at, 2)
            if old and old.get("scheduled_end_ms")
            else None,
            new_start_ms=round(float(new["commit_ms"]) + float(new["play_ms"]) - at, 2)
            if new
            else None,
            new_confirmed_to_play_ms=new.get("confirmed_to_play_ms") if new else None,
        )


def evaluate(folder, manifest=None, *, reference=None, source=None):
    run, summary = score(folder, reference=reference)
    if source:
        verify_input(source, run)
    with (folder / "speech.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    questions = list(question_rows(manifest, run, rows)) if manifest is not None else []
    audit = list(body_timings(run, rows))
    save_rows(folder / "original_questions.csv", questions)
    save_rows(folder / "body_timings.csv", audit)
    tts = summary["tts"]
    words = [r["body_to_play_ms"] for r in audit if r["body_to_play_ms"] != ""]
    q = [float(r["confirmed_to_play_ms"]) for r in questions if r["confirmed_to_play_ms"] != ""]
    opening = [b for b in run["blocks"] if b["source"] == int(rows[0]["source_start"])]
    # Count resubmissions and completed playback separately. A queued
    # translation can be replaced at a language change before it plays.
    played = coverage(
        {
            "final": run["final"],
            "commits": [
                dict(start=int(r["source_start"]), end=int(r["source_end"]))
                for r in rows
                if r.get("played_fully") == "1"
            ],
        }
    )
    result = dict(
        run=folder.name,
        server=run.get("serverPid"),
        confirmed_p95_ms=tts["confirmed_to_play_ms"]["p95_nearest_rank"],
        confirmed_n=tts["confirmed_to_play_ms"]["n"],
        over_2s=tts["confirmed_starts_over_2s"],
        body_p95_ms=stats(words).get("p95_nearest_rank"),
        body_n=len(words),
        question_p95_ms=stats(q).get("p95_nearest_rank"),
        question_n=len(q),
        asr_p95_ms=summary["asr_return_ms"]["p95"],
        timeouts=summary["over_200_ms"],
        rounds=len(run["rounds"]),
        timeout_pct=round(100 * summary["over_200_ms"] / len(run["rounds"]), 4),
        cer=summary["cer"]["cer"]
        if reference is not None
        else accuracy("".join(m["text"] for m in manifest), run["final"])["cer"],
        early=sum(bool(c.get("handoff")) for c in run["commits"]),
        duration_plans=sum("targetMs" in c.get("plan", {}) for c in run["commits"]),
        playback_mode=run.get("playback") or ("natural" if rows[0].get("natural") else "adaptive"),
        after_input_s=round(
            max(0, max(float(r.get("scheduled_end_ms") or 0) for r in rows) - run["elapsed"])
            / 1000,
            3,
        )
        if "elapsed" in run
        else None,
        predicted_mae_s=stats(
            [
                abs(float(r["predicted_s"]) - float(r["seconds"]))
                for r in rows
                if r.get("predicted_s") and r.get("seconds")
            ]
        ).get("mean"),
        trimmed_s=round(sum(float(r.get("quiet_trimmed_s") or 0) for r in rows), 4),
        opening_delay_ms=rows[0]["confirmed_to_play_ms"],
        opening_pcm_ms=rows[0].get("startup_pcm_ms"),
        opening_packet_gap_ms=rows[0].get("max_packet_gap_ms"),
        opening_tempo=round(
            sum(b["rawFrames"] for b in opening) / sum(b["frames"] for b in opening), 4
        )
        if opening
        else None,
        opening_max_tempo=max((b["speed"] for b in opening), default=None),
        first_sound_ms=tts["render_onset_ms"],
        complete=tts["uninterrupted_sentences"],
        submitted=len(rows),
        missing=tts["uncommitted_units"],
        repeated=tts["repeated_units"],
        playback_missing=played["uncommitted_units"],
        playback_repeated=played["repeated_units"],
        flushed_s=tts["flushed_pcm_s"],
        avg_tempo=tts["scheduled_tempo"],
        max_tempo=max(b["speed"] for b in run["blocks"]),
        tts_first_p50_ms=tts["request_first_ms"].get("p50"),
        tts_first_p95_ms=tts["request_first_ms"].get("p95"),
        tts_rtf_p50=tts["rtf"].get("p50"),
        tts_rtf_p95=tts["rtf"].get("p95"),
        footprint_mib=summary["memory"]["footprint_mib"]["max"],
        **audio_clock(run["blocks"]),
    )
    switches = [dict(run=folder.name, **x) for x in handovers(run, rows)]
    return result, switches


def pooled_scores(folders):
    """Pool individual samples across runs, leaving unobserved confirmations blank."""

    def samples(filename, column, *, completed=False):
        for folder in folders:
            with (folder / filename).open(encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    if completed and row["status"] != "done":
                        continue
                    if row[column] != "":
                        yield float(row[column])

    confirmed = list(samples("body_timings.csv", "confirmed_to_play_ms"))
    asr = list(samples("rounds.csv", "return_ms"))
    over = sum(x > 200 for x in asr)
    return {
        "runs": len(folders),
        "confirmed_to_play_ms": stats(confirmed),
        "over_2s": sum(x > 2000 for x in confirmed),
        "body_to_play_ms": stats(list(samples("body_timings.csv", "body_to_play_ms"))),
        "question_to_play_ms": stats(
            list(samples("original_questions.csv", "confirmed_to_play_ms"))
        ),
        "asr_return_ms": stats(asr),
        "tts_request_first_ms": stats(list(samples("speech.csv", "request_first_ms"))),
        "tts_rtf": stats(list(samples("speech.csv", "rtf", completed=True))),
        "over_200_ms": over,
        "timeout_pct": round(100 * over / len(asr), 4) if asr else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", type=Path)
    counts = p.add_mutually_exclusive_group()
    counts.add_argument("--pairs", type=int)
    counts.add_argument("--runs", type=int, help="Single-route runs with a reference transcript")
    p.add_argument("--reference", type=Path, help="UTF-8 reference for unscripted speech")
    p.add_argument("--source", type=Path, help="Verify PCM16 input against this WAV")
    p.add_argument("--mode", choices=("switch", "en"), default="switch")
    args = p.parse_args()
    single = args.runs is not None
    count = args.runs if single else args.pairs if args.pairs is not None else 3
    if count < 1:
        p.error("run count must be positive")
    if single != bool(args.reference):
        p.error("use --runs and --reference together for unscripted speech")
    manifest = None if single else json.loads((args.series / "manifest.json").read_text())
    reference = args.reference.read_text(encoding="utf-8") if single else None
    modes = (args.mode,) if single else ("switch", "en")
    results, switches, folders = [], [], []
    for i in range(1, count + 1):
        for mode in modes:
            folder = args.series if single and count == 1 else args.series / f"{mode}-{i}"
            row, events = evaluate(folder, manifest, reference=reference, source=args.source)
            folders.append(folder)
            results.append(row)
            switches.extend(events)
            print(row["run"], row["confirmed_p95_ms"], row["asr_p95_ms"], row["timeouts"])
    save_rows(args.series / "results.csv", results)
    save_rows(args.series / "switches.csv", switches)
    pools = (
        {}
        if single
        else {
            mode: pooled_scores([f for f in folders if f.name.startswith(mode + "-")])
            for mode in modes
        }
    )
    pools["all"] = pooled_scores(folders)
    (args.series / "pooled.json").write_text(json.dumps(pools, indent=2) + "\n")


if __name__ == "__main__":
    main()
