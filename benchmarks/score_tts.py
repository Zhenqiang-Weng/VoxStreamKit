"""Score one or several WebSocket + translation + optional streaming PCM replays."""

import argparse
import csv
import hashlib
import json
import re
import wave
from itertools import pairwise
from pathlib import Path

import numpy as np


def stats(values):
    if not values:
        return {}
    x = np.asarray(values)
    return {
        "n": len(x),
        "mean": round(float(x.mean()), 3),
        **{f"p{q}": round(float(np.percentile(x, q, method="linear")), 3) for q in (50, 95, 99)},
        # With only a few dozen commits the interpolated value can be below
        # the deadline even when fewer than 95% of phrases made it.
        "p95_nearest_rank": round(float(np.percentile(x, 95, method="inverted_cdf")), 3),
        "max": round(float(x.max()), 3),
    }


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        names = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, names)
        writer.writeheader()
        writer.writerows(rows)


def busy_seconds(rows):
    """Count overlapping HTTP lifetimes once, excluding idle and cancelled spans."""
    total, last = 0.0, 0.0
    for row in sorted(rows, key=lambda r: r["request_ms"]):
        start = row["request_ms"]
        end = start + row["elapsed_ms"]
        total += max(0, end - max(last, start))
        last = max(last, end)
    return total / 1000


def queue_stats(rows, duration):
    """Sample all committed but not playing jobs, even before HTTP admission."""
    samples = []
    for t in range(0, duration + 1, 200):
        pending = [r for r in rows if r["commit_ms"] <= t < r["wait_until_ms"]]
        samples.append(
            {
                "at_ms": t,
                "waiting": len(pending),
                "oldest_wait_ms": round(max((t - r["commit_ms"] for r in pending), default=0), 2),
            }
        )
    return samples


def overlaps_mt(rounds, translations):
    """Flag browser-observed request overlap, not GPU occupancy."""
    windows = sorted((t["at"], t["end"]) for t in translations if "end" in t)
    farthest, i = float("-inf"), 0
    for row in rounds:
        while i < len(windows) and windows[i][0] < row["at"]:
            farthest = max(farthest, windows[i][1])
            i += 1
        yield int(farthest > row["due"])


def coverage(run):
    # JavaScript span offsets are UTF-16 code units. Coverage means submitted
    # exactly once, not translated accurately, synthesized, or fully heard.
    units = len(run["final"].encode("utf-16-le")) // 2
    counts = np.zeros(units, dtype=int)
    for commit in run["commits"]:
        assert 0 <= commit["start"] < commit["end"] <= units
        counts[commit["start"] : commit["end"]] += 1
    return {
        "source_units": units,
        "uncommitted_units": int((counts == 0).sum()),
        "repeated_units": int((counts > 1).sum()),
    }


def question_handoffs(source, rows):
    """Diagnose short questions without changing the full latency distribution."""
    units = source.encode("utf-16-le")
    results = []
    for leader, question in pairwise(rows):
        start, end = question["source_start"], question["source_end"]
        if (
            leader["source_end"] != start
            or leader["language"] != question["language"]
            or not leader.get("played_fully")
            or "scheduled_end_ms" not in leader
            or "confirmed_to_play_ms" not in question
        ):
            continue
        before = units[2 * leader["source_start"] : 2 * start].decode("utf-16-le")
        text = units[2 * start : 2 * end].decode("utf-16-le")
        # An early handoff can leave a single separator attached to the
        # question. Keep offsets and both original timing anchors intact.
        if text.startswith(("。", "，", ",")):
            before, text = before + text[0], text[1:]
        if len(before) < 18 or not re.fullmatch(r"[^，,。.!！?？\n]{1,12}[?？]", text):
            continue
        at = question["commit_ms"] + question["play_ms"]
        lag = question["confirmed_to_play_ms"]
        # Browser and audio clocks advance in different quanta. Attribute
        # at most the observed delay even if their estimates slightly overlap.
        remaining = min(lag, max(0.0, leader["scheduled_end_ms"] - (at - lag)))
        results.append(
            {
                "source_start": start,
                "language": question["language"],
                "confirmed_to_play_ms": lag,
                "previous_audio_remaining_ms": round(remaining, 2),
                "extra_wait_ms": round(lag - remaining, 2),
            }
        )
    return results


def switch_delays(run):
    """Include the wait for a new live clause. Never match a later switch."""
    switches = run["switches"]
    result = []
    for i, event in enumerate(switches):
        begin = event["at"]
        end = switches[i + 1]["at"] if i + 1 < len(switches) else float("inf")
        first = next(
            (
                e
                for e in run["speech"]
                if e["phase"] == "first"
                and e["language"] == event["target"]
                and begin <= e["committed"] <= e["at"] < end
            ),
            None,
        )
        result.append(
            {
                "target": event["target"],
                "first_ms": round(first["at"] - begin, 2) if first else None,
            }
        )
    return result


def playback_stop(switches, at, source):
    """A switch can drain the full FIFO, keep one phrase or cut all old audio."""
    return next(
        (
            s["at"]
            for s in switches
            if s["at"] > at
            and not s.get("keepQueue")
            and (source is None or s.get("keep") != source)
        ),
        float("inf"),
    )


def playback(folder, run):
    """Reconstruct the scheduled mono mix from the actual returned PCM, not the input."""
    blocks = run["blocks"]
    raw = (folder / "speech.pcm").read_bytes()
    rate = blocks[0]["rate"]
    origin = run["start"]
    pcm = np.zeros(
        int((blocks[-1]["at"] + blocks[-1]["lead"] - origin) / 1000 * rate) + rate * 2,
        dtype="<i2",
    )
    offset, tail, lost, gaps = 0, 0, 0, 0
    intra_gaps, opening_gaps = [], []
    last_source = None
    for b in blocks:
        n, channels, at = b["frames"], b["channels"], b["at"]
        assert rate == b["rate"]
        chunk = np.frombuffer(raw, dtype="<i2", count=n * channels, offset=offset)
        chunk = chunk.reshape(n, channels).mean(axis=1).astype("<i2")
        offset += n * channels * 2
        start = round((at + b["lead"] - origin) * rate / 1000)
        # performance.now and AudioContext advance in different quanta.
        if abs(start - tail) < 0.015 * rate:
            start = tail
        stop = playback_stop(run["switches"], at, b.get("source"))
        end = start + n
        if np.isfinite(stop):
            end = min(end, round((stop - origin) * rate / 1000))
        kept = max(0, end - start)
        if kept:
            if tail and start - tail > rate * 0.020:
                gaps += 1
                if last_source is not None and last_source == b.get("source"):
                    intra_gaps.append(1000 * (start - tail) / rate)
                    if last_source == blocks[0]["source"]:
                        opening_gaps.append(intra_gaps[-1])
            pcm[start:end] = chunk[:kept]
            tail = end
            last_source = b.get("source")
        lost += n - kept
    assert offset == len(raw)
    pcm = pcm[:tail]
    with wave.open(str(folder / "playback.wav"), "wb") as handle:
        handle.setparams((1, 2, rate, len(pcm), "NONE", ""))
        handle.writeframes(pcm.tobytes())
    hop = rate // 100
    window = pcm[: len(pcm) // hop * hop].astype(float).reshape(-1, hop)
    voiced = (window**2).mean(axis=1) > (32768 * 10 ** (-48 / 20)) ** 2
    onset = int(np.flatnonzero(voiced[:-1] & voiced[1:])[0]) * 10
    return {
        "first_non_silent_ms": onset,
        "tail_ms": round(1000 * len(pcm) / rate - run["rounds"][-1]["end"], 1),
        "scheduled_s": round(tail / rate, 3),
        "flushed_pcm_s": round(lost / rate, 3),
        "pauses_over_20ms_including_between_sentences": gaps,
        "within_phrase_gaps_ms": (stats(intra_gaps) or {"n": 0}) if "source" in blocks[0] else None,
        "opening_gaps_ms": (stats(opening_gaps) or {"n": 0}) if "source" in blocks[0] else None,
        "scheduled_tempo": round(
            sum(b.get("rawFrames", b["frames"]) for b in blocks) / sum(b["frames"] for b in blocks),
            4,
        ),
        "render_onset_ms": round(run["render"]["onset"] - origin, 2) if run.get("render") else None,
        "last_ended_tail_ms": (
            round(blocks[-1]["ended"] - origin - run["rounds"][-1]["end"], 2)
            if "ended" in blocks[-1]
            else None
        ),
    }


def validate_rounds(run, rows):
    # A finish following a preview can perform one more real decode at
    # the same offset. Count it as a final return, not a missing packet.
    duration = run["packets"] * 20
    ends = list(range(200, duration + 1, 200))
    if len(rows) == len(ends) + 1:
        last = run["rounds"][-1]
        # Older captures did not record the ASR event type.
        assert last.get("final", True) and last["stable"] == run["final"] and not last["preview"]
        ends.append(duration)
        rows[-1]["phase"] = "final"
    assert [r["end_ms"] for r in rows] == ends


def verify_input(source, run):
    """Compare the PCM used to render a video with the actual WebSocket payloads."""
    with wave.open(str(source), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16")
        data = wav.readframes(wav.getnframes())
    sent = run.get("inputPcm")
    if (
        not sent
        or sent["samples"] * 2 != len(data)
        or sent["sha256"] != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError("Original audio does not match the measured ASR input")


def score(folder, *, reference=None):
    run = json.loads((folder / "run.json").read_text())
    if "ERROR:" in (folder / "server.log").read_text():
        raise ValueError(f"Server reported an error. Inspect {folder / 'server.log'}")
    origin = run["start"]
    rows = [
        {
            "end_ms": r["end"],
            "phase": "confirm" if r["end"] % 1000 == 0 else "preview",
            "return_ms": round(r["at"] - r["due"], 3),
            "compute_ms": r["compute"],
        }
        for r in run["rounds"]
    ]
    assert not run["errors"] and run["done"]
    validate_rounds(run, rows)
    for row, overlap in zip(rows, overlaps_mt(run["rounds"], run["mt"]), strict=True):
        row["mt_in_flight"] = overlap
    save_rows(folder / "rounds.csv", rows)
    memory = [
        {"at_ms": round(m["t"] - run["epoch"] - origin, 1)}
        | {f"{k}_mib": m[k] / 1024 for k in ("rss", "footprint") if k in m}
        for m in run["mem"]
        if 0 <= m["t"] - run["epoch"] - origin < rows[-1]["end_ms"]
    ]
    save_rows(folder / "memory.csv", memory)
    summary = {
        "asr_return_ms": stats([r["return_ms"] for r in rows]),
        "confirm_ms": stats([r["return_ms"] for r in rows if r["phase"] == "confirm"]),
        "final_ms": stats([r["return_ms"] for r in rows if r["phase"] == "final"]),
        "preview_ms": stats([r["return_ms"] for r in rows if r["phase"] == "preview"]),
        "asr_compute_ms": stats([r["compute_ms"] for r in rows]),
        "over_200_ms": sum(r["return_ms"] > 200 for r in rows),
        "first_asr_ms": round(run["firstWord"], 2),
        "memory": {k: stats([r[k] for r in memory]) for k in memory[0] if k.endswith("_mib")},
        "allocated_sentences": len(run.get("commits", [])),
        "mt_ms": stats([r["end"] - r["at"] for r in run["mt"] if r["status"] == 200]),
        "mt_cancelled": sum(r["status"] == "AbortError" for r in run["mt"]),
        "mt_failed": sum(r["status"] not in (200, "AbortError") for r in run["mt"]),
        "mt_context_requests": sum(bool(r.get("context")) for r in run["mt"]),
        "mt_budget_requests": sum(bool(r.get("speech_budget")) for r in run["mt"]),
        "mt_forecasts": sum(e["phase"] == "start" for e in run.get("forecasts", [])),
        "mt_verified_forecasts": sum(e["phase"] == "hit" for e in run.get("forecasts", [])),
        "mt_priority": run.get("endInfo", {}).get("translation_priority"),
        "asr_with_mt_ms": stats([r["return_ms"] for r in rows if r["mt_in_flight"]]),
        "asr_without_mt_ms": stats([r["return_ms"] for r in rows if not r["mt_in_flight"]]),
        "over_200_with_mt": sum(r["return_ms"] > 200 and r["mt_in_flight"] for r in rows),
    }
    if run["speech"]:
        utterances = {}
        plans = {
            (c["start"], c["end"], c["language"]): c["plan"]
            for c in run["commits"]
            if c.get("plan")
        }
        for e in run["speech"]:
            at = e["at"]
            received = e.get("receivedAt", at)
            row = utterances.setdefault(
                (e["committed"], e["start"], e["language"]),
                {
                    "language": e["language"],
                    "source_start": e["start"],
                    "source_end": e["end"],
                    "commit_ms": round(e["committed"] - origin, 2),
                    "status": "cancelled",
                },
            )
            if e["phase"] == "queued":
                if e.get("natural"):
                    row["natural"] = 1
                    row["predicted_s"] = round(e["predicted"], 4)
                    row["predicted_silence_s"] = round(e["pause"], 4)
                    row["profile_samples"] = e["observations"]
                    row["remaining_s"] = round(e["remaining"], 4)
                plan = plans.get((e["start"], e["end"], e["language"]))
                if plan:
                    row["speech_budget"] = plan["budget"]
                    row["target_playback_ms"] = plan.get("targetMs")
                    row["observed_unit_ms"] = plan.get("unitMs")
                    row["estimated_backlog_ms"] = plan["backlogMs"]
                    row["first_packet_reserve_ms"] = plan.get("reserveMs")
                    row["next_ready"] = int(plan["nextReady"])
            if e["phase"] == "start":
                row["request_ms"] = round(received - origin, 2)
                row["prefetch_ms"] = round(max(0, e["committed"] - received), 2)
            if e["phase"] == "first":
                if "speaker" in e:
                    row["speaker"] = e["speaker"]
                    row["live_voice"] = int(bool(e.get("liveVoice")))
                row["first_ms"] = round(at - e["committed"], 2)
                row["request_first_ms"] = round(received - origin - row["request_ms"], 2)
                row["pcm_ready_before_commit_ms"] = round(max(0, e["committed"] - received), 2)
            if e["phase"] in {"first", "scheduled"} and "lead" in e:
                row["play_ms"] = round(at - e["committed"] + e["lead"], 2)
                row["buffer_ms"] = round(row["play_ms"] - row["first_ms"], 2)
            if e["phase"] == "end":
                row["status"] = "done"
                if "maxPacketGap" in e:
                    row["max_packet_gap_ms"] = round(e["maxPacketGap"], 2)
                row["seconds"] = round(e["seconds"], 3)
                row["elapsed_ms"] = round(received - origin - row["request_ms"], 2)
                row["rtf"] = round(row["elapsed_ms"] / (1000 * e["seconds"]), 4)
            if e["phase"] == "drained":
                if "silence" in e:
                    row["silence_s"] = round(e["silence"], 4)
                row["scheduled_end_ms"] = round(at - origin + e["lead"], 2)
                row["scheduled_s"] = round(e["played"], 4)
            if e["phase"] == "buffered":
                row["startup_pcm_ms"] = round(1000 * e["reserve"], 2)
            if e["phase"] == "cancel":
                row["unscheduled_s"] = round(e["pending"], 4)
            if "trimmed" in e:
                row["quiet_trimmed_s"] = round(e["trimmed"], 4)
            if e["phase"] == "error":
                row["status"] = "failed"
        all_rows = list(utterances.values())
        confirmed_at = [(len(b["stable"].encode("utf-16-le")) // 2, b["at"]) for b in run["rounds"]]
        for r in all_rows:
            stop = (
                playback_stop(run["switches"], origin + r["commit_ms"], r["source_start"]) - origin
            )
            if np.isfinite(stop):
                r["cutoff_ms"] = round(stop, 2)
            start = r["commit_ms"] + r.get("play_ms", float("inf"))
            r["wait_until_ms"] = round(min(start, stop), 2)
            if "request_ms" in r:
                r["admission_ms"] = round(max(0, r["request_ms"] - r["commit_ms"]), 2)
            if "play_ms" in r:
                r["started_playback"] = int(start < stop)
                # Older captures have only raw duration and used normal tempo.
                end = r.get("scheduled_end_ms", start + 1000 * r.get("seconds", 0))
                r["played_fully"] = int("seconds" in r and "unscheduled_s" not in r and end <= stop)
                if r["started_playback"]:
                    for key, pos in (
                        ("first_stable_to_play_ms", r["source_start"] + 1),
                        ("confirmed_to_play_ms", r["source_end"]),
                    ):
                        confirmed = next((at for n, at in confirmed_at if n >= pos), None)
                        if confirmed is not None:
                            r[key] = round(start + origin - confirmed, 2)
                    if "confirmed_to_play_ms" in r:
                        r["confirmed_to_commit_ms"] = round(
                            r["confirmed_to_play_ms"] - r["play_ms"], 2
                        )
        backlog = queue_stats(all_rows, rows[-1]["end_ms"])
        save_rows(folder / "queue.csv", backlog)
        save_rows(folder / "speech.csv", all_rows)
        done = [r for r in all_rows if r["status"] == "done"]
        seconds = sum(r["seconds"] for r in done)
        elapsed = busy_seconds(done)
        per_request = sum(r["elapsed_ms"] for r in done) / 1000
        first = next(e["at"] for e in run["speech"] if e["phase"] == "first")
        summary["tts"] = {
            **coverage(run),
            "preparations": len(run.get("preparations", [])),
            "preparations_adopted": sum(r.get("prefetch_ms", 0) > 0 for r in all_rows),
            "warm_starts": sum(bool(b.get("warm")) for b in run["blocks"]),
            "question_handoffs": question_handoffs(run["final"], all_rows),
            "budgeted_commits": sum(bool(c.get("plan")) for c in run["commits"]),
            "switches": switch_delays(run),
            "quiet_trimmed_s": round(sum(r.get("quiet_trimmed_s", 0) for r in all_rows), 3),
            "first_commit_ms": all_rows[0]["commit_ms"],
            "oldest_wait_ms": stats([b["oldest_wait_ms"] for b in backlog]),
            "waiting_phrases": stats([b["waiting"] for b in backlog]),
            "flushed_unscheduled_s": round(sum(r.get("unscheduled_s", 0) for r in all_rows), 3),
            "completed": len(done),
            "cancelled": sum(r["status"] == "cancelled" for r in all_rows),
            "failed": sum(r["status"] == "failed" for r in all_rows),
            "seconds": round(seconds, 3),
            "generation_seconds": round(elapsed, 3),
            "batch_rtf": round(elapsed / seconds, 4),
            "weighted_request_rtf": round(per_request / seconds, 4),
            "audible_starts": sum(r.get("started_playback", 0) for r in all_rows),
            "starts_over_2s": sum(
                r["play_ms"] > 2000 for r in all_rows if r.get("started_playback")
            ),
            "confirmed_starts_over_2s": sum(
                r["confirmed_to_play_ms"] > 2000 for r in all_rows if "confirmed_to_play_ms" in r
            ),
            "uninterrupted_sentences": sum(r.get("played_fully", 0) for r in all_rows),
            "rtf": stats([r["rtf"] for r in done]),
            "from_stream_start_ms": round(first - origin, 2),
            "from_voice_onset_ms": round(first - run["onset"], 2),
            **{
                key: stats(
                    [
                        r[key]
                        for r in all_rows
                        if key in r
                        and (key not in ("play_ms", "buffer_ms") or r["started_playback"])
                    ]
                )
                for key in (
                    "first_ms",
                    "admission_ms",
                    "request_first_ms",
                    "prefetch_ms",
                    "pcm_ready_before_commit_ms",
                    "play_ms",
                    "buffer_ms",
                    "confirmed_to_play_ms",
                    "confirmed_to_commit_ms",
                    "first_stable_to_play_ms",
                )
            },
            **playback(folder, run),
        }
    if reference is not None:
        if __package__:
            from .compare import accuracy
        else:
            from compare import accuracy
        summary["cer"] = accuracy(reference, run["final"])
        if not summary["cer"]["chars"]:
            raise ValueError("Empty reference transcript")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return run, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--reference", type=Path, help="Independent UTF-8 transcript for CER")
    args = p.parse_args()
    transcript = args.reference.read_text(encoding="utf-8") if args.reference else None
    reference = None
    for folder in args.runs:
        run, summary = score(folder, reference=transcript)
        print(folder, json.dumps(summary, indent=2))
        if reference:
            print("ASR final identical:", run["final"] == reference["final"])
            print("MT final identical:", run["translation"] == reference["translation"])
            for k in ("stable", "preview"):
                print(
                    k,
                    "changes",
                    sum(
                        r[k] != base[k]
                        for r, base in zip(run["rounds"], reference["rounds"], strict=True)
                    ),
                )
        reference = run


if __name__ == "__main__":
    main()
