"""Summarize a complete vox-live JSONL log using nearest-rank quantiles."""

import argparse
import json
import math
from pathlib import Path


def timing(values):
    ordered = sorted(values)
    if not ordered:
        return None
    result = {"n": len(ordered)}
    for p in (50, 95, 99, 100):
        result[f"p{p}"] = round(ordered[math.ceil(p * len(ordered) / 100) - 1], 3)
    return result


def summarize(rows, reference=None):
    if not rows or rows[-1]["type"] != "done" or any(r["type"] == "done" for r in rows[:-1]):
        raise ValueError("Expected one complete vox-live run")
    done = rows[-1]
    audio = [r for r in rows if r["type"] in {"partial", "final"}]
    finals = [r for r in audio if r["type"] == "final"]
    if done["finals"] != len(finals):
        raise ValueError("Missing final transcripts")
    active = [r for r in audio if "round_ms" in r and "compute_ms" in r]
    translated = [r for r in rows if r["type"] == "translation"]
    pcm = [r for r in rows if r["type"] == "first_audio"]
    playback = [r for r in rows if r["type"] == "simulated_playback"]
    text = "".join(r["text"] for r in finals)
    if any("source" not in r for r in translated + pcm):
        raise ValueError("Missing source spans in translation or speech events")
    if translated and "".join(r["source"] for r in translated).split() != text.split():
        raise ValueError("Translated source differs from the confirmed transcript")
    if (pcm or done["synthesized_frames"]) and (
        [(r["source"], r["text"]) for r in pcm] != [(r["source"], r["text"]) for r in translated]
    ):
        raise ValueError("Translation and speech order or count mismatch")
    if playback and (
        [(r["segment"], r["end_ms"]) for r in playback]
        != [(r["segment"], r["end_ms"]) for r in pcm]
        or done["rendered_frames"] != done["synthesized_frames"]
    ):
        raise ValueError("Playback and speech order, count or frame mismatch")
    summary = dict(done)
    del summary["type"]
    handoffs = {r["segment"] + 1 for r in audio if r.get("handoff")}
    summary.update(
        first_text_ms=next((r["at_ms"] for r in audio if r["text"]), None),
        asr_round_ms=timing(r["round_ms"] for r in active),
        asr_compute_ms=timing(r["compute_ms"] for r in active),
        asr_queue_ms=timing(max(0, r["round_ms"] - r["compute_ms"]) for r in active),
        asr_schedule_ms=timing(r["schedule_ms"] for r in active if "schedule_ms" in r),
        over_200_ms=sum(r["round_ms"] > 200 for r in active),
        token_limit_hits=sum(bool(r.get("limit_hit")) for r in active),
        handoffs=len(handoffs),
        translations=len(translated),
        synthesis_ms=round(done["synthesized_frames"] / 48, 3),
        **{
            k: sum(bool(r.get(k)) for r in translated)
            for k in ("pretranslated", "repaired", "retried", "needs_review")
        },
    )
    for key in ("mlx_peak", "resident_peak"):
        if any(key in row for row in active):
            summary[key] = max(row.get(key, 0) for row in active)
    first = {}
    for r in active:
        if r["segment"] in handoffs:
            first.setdefault(r["segment"], r["round_ms"])
    summary["after_handoff_ms"] = timing(first.values())
    for name, events in (
        ("translation", translated),
        ("first_pcm", pcm),
        ("simulated_start", playback),
    ):
        summary[f"confirmed_to_{name}_ms"] = timing(r["since_final_ms"] for r in events)
    if pcm:
        summary["translation_to_pcm_ms"] = timing(
            b["at_ms"] - a["at_ms"] for a, b in zip(translated, pcm, strict=True)
        )
    if playback:
        summary["pcm_to_simulated_start_ms"] = timing(
            b["at_ms"] - a["at_ms"] for a, b in zip(pcm, playback, strict=True)
        )
        if "elapsed_ms" in done and "input_ms" in done:
            summary["drain_ms"] = round(done["elapsed_ms"] - done["input_ms"], 3)
    if reference is not None:
        from benchmarks.compare import accuracy

        summary["asr_accuracy"] = accuracy(reference, text)
    return summary


def split_sessions(rows):
    """Separate sequential recordings while validating the per-file clocks."""
    chunks = []
    block = []
    for r in rows:
        if r.get("input_index", 0) != len(chunks):
            raise ValueError("Unexpected input index")
        block.append(r)
        if r["type"] == "done":
            chunks.append(block)
            block = []
    if block or not chunks:
        raise ValueError("Missing done for input")
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path, help="Independent UTF-8 ASR labels")
    args = parser.parse_args()
    ref = args.reference.read_text(encoding="utf-8") if args.reference else None
    results = {}
    for path in args.logs:
        with path.open(encoding="utf-8") as f:
            runs = split_sessions(json.loads(line) for line in f)
        for i, run in enumerate(runs):
            key = str(path) if len(runs) == 1 else f"{path}#{i}"
            results[key] = summarize(run, ref)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
