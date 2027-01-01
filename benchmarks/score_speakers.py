"""Compare the actual browser output to disjoint, single-speaker source clips.

The replay never sees this manifest. Each source (cid) has an enrollment clip
followed by at least one held-out clip. Values are cosines, not probabilities.
"""

import argparse
import csv
import hashlib
import json
import wave
from bisect import bisect_right
from itertools import accumulate, groupby
from pathlib import Path

import numpy as np

from voxstreamkit.speakers import SpeakerEncoder

from .compare import normalize
from .edges import align
from .score_tts import save_rows, stats, verify_input


def audio(path):
    with wave.open(str(path)) as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("Expected mono PCM16 WAV")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2"), wav.getframerate()


def embedding_input(pcm, rate):
    x = pcm.astype(np.float32) / 32768
    if rate == 16000:
        return x
    if rate != 48000:
        raise ValueError("Expected 16 or 48 kHz")
    kernel = np.sinc(np.arange(-48, 49) * 0.31) * np.kaiser(97, 8)
    return np.convolve(x, (kernel / kernel.sum()).astype(np.float32), "same")[::3]


def sources(manifest, source, embed):
    pcm, rate = audio(source)
    if rate != 16000:
        raise ValueError("Source must be 16 kHz")
    groups = []
    seen = set()
    end = 0
    for cid, group in groupby(manifest, lambda m: m["cid"]):
        clips = list(group)
        if len(clips) < 2 or cid in seen:
            raise ValueError("Group at least two contiguous clips for each speaker")
        seen.add(cid)
        vectors = []
        for clip in clips:
            left, right = (round(clip[k] * 16) for k in ("start_ms", "end_ms"))
            if not end <= left < right <= len(pcm):
                raise ValueError("Invalid source time range")
            end = right
            segment = pcm[left:right]
            if hashlib.sha256(segment.tobytes()).hexdigest() != clip["pcm_sha256"]:
                raise ValueError("Source clip checksum mismatch")
            vectors.append(embed(embedding_input(segment, rate)))
        mean = np.mean(vectors[1:], axis=0)
        groups.append(
            dict(
                first=vectors[0],
                centroid=mean / np.linalg.norm(mean),
                start_ms=clips[0]["start_ms"],
                held_out_ms=clips[1]["start_ms"],
                text=normalize("".join(x["text"] for x in clips)),
            )
        )
    return groups


def source_indices(groups, final, commits):
    ref = "".join(g["text"] for g in groups)
    limits = list(accumulate(len(g["text"]) for g in groups))
    mapping, _ = align(ref, normalize(final))
    units = final.encode("utf-16-le")

    def pos(n):
        return mapping[len(normalize(units[: 2 * n].decode("utf-16-le")))]

    for commit in commits:
        a, b = pos(commit["start"]), pos(commit["end"])
        yield min(len(limits) - 1, bisect_right(limits, (a + b) // 2))


def exact_phrases(folder, run, rows):
    """Read scheduled PCM by source span without quantizing two browser clocks."""
    from .score_tts_series import audio_clock

    blocks = run["blocks"]
    audit = audio_clock(blocks)
    if not audit or any(
        audit[key] for key in ("missing_ended", "early_ended", "gaps", "scheduled_overlaps")
    ):
        raise ValueError("Exact audio requires a continuous, verified playback clock")
    # A language switch can cancel a buffered sentence before its first
    # node exists. Only ignore it if a full replacement covers the same span.
    played = [r for r in rows if r.get("played_fully") == "1"]
    spans = {(r["source_start"], r.get("source_end")) for r in played}
    for row in rows:
        if row.get("played_fully") == "1":
            continue
        span = (row["source_start"], row.get("source_end"))
        if row.get("play_ms") or not row.get("unscheduled_s") or span not in spans:
            raise ValueError("Cannot score partial or interrupted speech by block")
    raw = np.memmap(folder / "speech.pcm", dtype="<i2", mode="r")
    offset = 0
    segments = {}
    for start, group in groupby(blocks, key=lambda b: b["source"]):
        if start in segments:
            raise ValueError("Ambiguous playback of the same source range")
        frames = []
        for b in group:
            if b["rate"] != 48000:
                raise ValueError("Expected 48 kHz playback")
            size = b["frames"] * b["channels"]
            samples = raw[offset : offset + size].reshape(b["frames"], b["channels"])
            frames.append(samples.mean(axis=1).astype("<i2"))
            offset += size
        segments[start] = np.concatenate(frames)
    if offset != len(raw) or list(segments) != [int(r["source_start"]) for r in played]:
        raise ValueError("Playback frames and spoken ranges disagree")
    return segments


def compare_run(folder, groups, source, embed, *, exact=False):
    run = json.loads((folder / "run.json").read_text())
    verify_input(source, run)
    with (folder / "speech.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if exact:
        segments = exact_phrases(folder, run, rows)
    else:
        pcm, rate = audio(folder / "playback.wav")
    gallery = np.stack([g["centroid"] for g in groups])
    inputs = np.stack([g["first"] for g in groups]) @ gallery.T
    turns = [e for e in run.get("speakers", []) if e["index"]]
    # Relate anonymous, online IDs to source groups only after the replay.
    edges = [g["start_ms"] for g in groups]
    enrolled = {}
    for e in turns:
        group = max(0, bisect_right(edges, e["start_ms"] + 20) - 1)
        if e["index"] not in enrolled:
            if e["start_ms"] + 2400 > groups[group]["held_out_ms"]:
                raise ValueError("Voice prompt overlaps a held-out scoring clip")
            enrolled[e["index"]] = group
    indices = source_indices(groups, run["final"], run["commits"])
    detail, parts = [], [[] for g in groups]
    for i, (row, commit, expected) in enumerate(zip(rows, run["commits"], indices, strict=True), 1):
        if row["started_playback"] != "1":
            continue
        start = float(row["commit_ms"]) + float(row["play_ms"])
        end = float(row["scheduled_end_ms"])
        if exact:
            signal = embedding_input(segments[commit["start"]], 48000)
        else:
            signal = embedding_input(
                pcm[round(start * rate / 1000) : round(end * rate / 1000)], rate
            )
        parts[expected].append(signal)
        scores = gallery @ embed(signal)
        tag = commit.get("speaker", 0)
        live = row.get("live_voice") == "1"
        detail.append(
            dict(
                id=i,
                source=expected + 1,
                language=commit["language"],
                speaker=tag,
                live_voice=int(live),
                correct_route=int(live and enrolled.get(tag) == expected),
                start_ms=round(start, 2),
                end_ms=end,
                nearest=int(scores.argmax()) + 1,
                cosine=round(float(scores[expected]), 4),
                correct_nearest=int(scores.argmax() == expected),
                **{f"score_{k + 1}": round(float(v), 4) for k, v in enumerate(scores)},
            )
        )
    scores = np.stack([embed(np.concatenate(p)) for p in parts]) @ gallery.T
    return dict(
        run=folder.name,
        phrases=len(detail),
        full_voice=sum(q["live_voice"] for q in detail),
        correct_route=sum(q["correct_route"] for q in detail),
        nearest=sum(q["correct_nearest"] for q in detail),
        source_nearest=int((inputs.argmax(axis=1) == np.arange(len(groups))).sum()),
        cosine=stats([q["cosine"] for q in detail]),
        source_cosine=inputs.diagonal().round(4).tolist(),
        grouped=scores.round(4).tolist(),
        grouped_nearest=int((scores.argmax(axis=1) == np.arange(len(groups))).sum()),
        grouped_mean=round(float(np.trace(scores) / len(groups)), 4),
    ), detail


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, action="append", default=[])
    parser.add_argument("--exact-blocks", action="store_true", help="Use verified PCM block spans")
    args = parser.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    embed = SpeakerEncoder(
        ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
    )
    groups = sources(json.loads(args.manifest.read_text()), args.source, embed)
    reports = []
    name = "voices_exact" if args.exact_blocks else "voices"
    for i, folder in enumerate([args.folder, *args.baseline]):
        result, rows = compare_run(folder, groups, args.source, embed, exact=args.exact_blocks)
        save_rows(args.folder / (f"{name}.csv" if not i else f"{name}_baseline_{i}.csv"), rows)
        print(
            result["run"],
            result["correct_route"],
            result["nearest"],
            result["cosine"],
            result["grouped_mean"],
            result["grouped_nearest"],
            flush=True,
        )
        reports.append(result)
    (args.folder / f"{name}.json").write_text(
        json.dumps(
            dict(evaluator=args.model.name, current=reports[0], baselines=reports[1:]),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
