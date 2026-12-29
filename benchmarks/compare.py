"""Paired streaming tests on WAVs with optional labels. Excludes model load and warm-up."""

import argparse
import csv
import json
import statistics
import unicodedata
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from qwen_asr_streamkit import Stream, StreamConfig, load_backend
from qwen_asr_streamkit.inputs import wav_packets

ROOT = Path(__file__).parent
PROFILES = {
    "reference": dict(encoder_cache="off"),
    "exact": dict(encoder_cache="exact"),
    "shift": dict(encoder_cache="exact", text_kv="shift"),
    "block": dict(encoder_cache="block"),
    "block_shift": dict(encoder_cache="block", text_kv="shift"),
    "segments": dict(encoder_cache="exact", segment_ms=30_000),
    "hard24": dict(segment_ms=24000),
    "rolling16": dict(segment_ms=16000, overlap_ms=4000),
    "rolling24": dict(segment_ms=24000, overlap_ms=8000),
    "rolling32": dict(segment_ms=32000, overlap_ms=8000),
    "shift24": dict(segment_ms=24000, overlap_ms=8000, text_kv="shift"),
    "block24": dict(segment_ms=24000, overlap_ms=8000, encoder_cache="block"),
    "single": dict(window_chunks=1, encoder_cache="off", segment_ms=30_000),
}
TAIL_PROFILES = ("posterior24", "hotwords24")


def normalize(text, han=False):
    chars = unicodedata.normalize("NFKC", text).casefold()
    if han:
        return "".join(c for c in chars if "\u3400" <= c <= "\u9fff")
    return "".join(c for c in chars if c.isalnum())


def distance(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = row
    return prev[-1]


def accuracy(ref, text, han=False):
    if ref is None:
        return None
    ref = normalize(ref, han)
    errors = distance(ref, normalize(text, han))
    return dict(
        chars=len(ref), errors=errors, cer=round(100 * errors / len(ref), 3) if ref else None
    )


def occurrences(text, words):
    if text is None:
        return None
    text = normalize(text)
    return {w: text.count(normalize(w)) for w in words}


def run(model, audio, config):
    stream = Stream(model, config)
    events = []
    # Queueing is simulated from actual cumulative audio time, without sleeping.
    for start in range(0, len(audio), 320):
        events.extend(stream.feed(audio[start : start + 320]))
    events.extend(stream.finish())
    return events


def summarize(events, ref, baseline):
    text = "".join(e.text for e in events if e.final)
    steps = [e for e in events if e.stats is not None]
    rows = []
    ready = 0
    for e in steps:
        ready = max(ready, e.end_ms) + e.stats.compute_ms
        rows.append(
            dict(
                end_ms=e.end_ms,
                segment=e.segment,
                lag_ms=round(ready - e.end_ms, 3),
                **asdict(e.stats),
            )
        )
    timings = np.array([r["compute_ms"] for r in rows])
    # At an exact chunk boundary finish() may score an extra branch in a
    # separate event. A partial chunk already includes this time in its stats.
    revisions = [e.revision for e in events if e.revision]
    finish_ms = sum(e.revision.compute_ms for e in events if e.revision and e.stats is None)
    handoff_ms = sum(e.handoff.compute_ms for e in events if e.handoff)
    end = steps[-1].end_ms

    def avg(field):
        return round(statistics.mean(row[field] for row in rows), 3)

    def median(start, stop):
        x = [r["compute_ms"] for r in rows if start < r["end_ms"] <= stop]
        return round(statistics.median(x), 2) if x else None

    metrics = dict(
        seconds=round(end / 1000, 4),
        steps=len(steps),
        segments=sum(e.final for e in events),
        cer=accuracy(ref, text),
        han=accuracy(ref, text, han=True),
        rtf=round(float((timings.sum() + finish_ms + handoff_ms) / end), 4),
        handoff_ms=round(handoff_ms, 3),
        p50_ms=round(float(np.percentile(timings, 50)), 2),
        p95_ms=round(float(np.percentile(timings, 95)), 2),
        max_lag_ms=max(r["lag_ms"] for r in rows),
        early_p50_ms=median(0, 30000),
        late_p50_ms=median(max(0, end - 30000), end),
        encoder_mean_ms=avg("encoder_ms"),
        prefill_mean_ms=avg("prefill_ms"),
        cached_cnn_blocks=sum(r["cached_cnn_blocks"] for r in rows),
        cached_mel_frames=sum(r["cached_mel_frames"] for r in rows),
        cached_encoder_kv=sum(r["cached_encoder_kv"] for r in rows),
        cached_text_kv=sum(r["cached_text_kv"] for r in rows),
        max_prefix=max(r["prefix_tokens"] for r in rows),
        token_limit_steps=sum(r["limit_hit"] for r in rows),
        prior_hits=sum(r["prior_hits"] for r in rows),
        rescored_endpoints=len(revisions),
        alternate_branches=sum(r.candidates - 1 for r in revisions),
        revised_endpoints=sum(r.changed for r in revisions),
        rescore_ms=round(sum(r.compute_ms for r in revisions), 2),
        final_chars=len(normalize(text)),
    )
    if baseline is not None:
        base, base_text = baseline
        if len(steps) != len(base):
            raise ValueError("The paired runs used different audio time steps")
        metrics["changed_steps"] = sum(
            a.token_ids != b.token_ids for a, b in zip(steps, base, strict=True)
        )
        metrics["final_edits"] = distance(normalize(text), normalize(base_text))
    return metrics, rows, (steps, text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B-hf")
    p.add_argument("--backend", default="mlx", choices=["mlx", "torch"])
    p.add_argument("--device", default="auto")
    p.add_argument("--bits", type=int, choices=[4, 8])
    p.add_argument("--inputs", nargs="+", default=["fleurs", "narration"])
    p.add_argument(
        "--profiles", nargs="+", choices=[*PROFILES, *TAIL_PROFILES], default=list(PROFILES)
    )
    p.add_argument("--unlabeled", action="store_true", help="Skip CER and compare to first run")
    p.add_argument("--hotword", action="append", default=[], help="Bias only hotwords24")
    p.add_argument("--hotword-bonus", type=float, default=3.0)
    p.add_argument("--history-weight", type=float, default=StreamConfig.history_weight)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--chunk-ms", type=int, default=1000)
    p.add_argument("--window-chunks", type=int, default=4)
    p.add_argument("--refresh", type=int, default=8)
    p.add_argument("--probe", action="store_true", help="MLX layer-wise KV insertion probe")
    p.add_argument("--mlx-cache-mib", type=int, default=128)
    args = p.parse_args()
    if "hotwords24" in args.profiles and not args.hotword:
        p.error("hotwords24 needs at least one --hotword")
    if any(not normalize(term) for term in args.hotword):
        p.error("Each --hotword needs letters or numbers for scoring")
    profiles = dict(PROFILES)
    posterior = dict(**profiles["rolling24"], rescore=True, history_weight=args.history_weight)
    profiles["posterior24"] = posterior
    profiles["hotwords24"] = dict(
        **posterior, hotwords=tuple(args.hotword), hotword_bonus=args.hotword_bonus
    )
    if args.backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(args.mlx_cache_mib * 1024**2)
    args.out.mkdir(parents=True, exist_ok=True)
    config = StreamConfig(
        chunk_ms=args.chunk_ms,
        window_chunks=args.window_chunks,
        segment_ms=600_000,
        profile=True,
        text_refresh=args.refresh,
    )
    started = perf_counter()
    model = load_backend(args.model, backend=args.backend, device=args.device, mlx_bits=args.bits)
    print("Loaded", model.name, round(perf_counter() - started, 2), "s", flush=True)
    for name in args.inputs:
        path = ROOT / "data" / name
        audio = np.concatenate(list(wav_packets(path.with_suffix(".wav"))))
        reference = None if args.unlabeled else path.with_suffix(".txt").read_text(encoding="utf-8")
        if args.probe:
            if args.backend != "mlx":
                p.error("--probe requires --backend mlx")
            from probe import probe

            probe(model, audio, args.out / f"{name}-probe", args.refresh)
        baseline = None
        base_config = replace(config, **profiles[args.profiles[0]])
        for label in args.profiles:
            current = replace(config, **profiles[label])
            run(model, audio[:160000], current)
            if args.backend == "mlx":
                mx.reset_peak_memory()
            start = perf_counter()
            events = run(model, audio, current)
            elapsed = perf_counter() - start
            metrics, rows, pair = summarize(events, reference, baseline)
            if args.hotword:
                metrics.update(
                    reference_counts=occurrences(reference, args.hotword),
                    hypothesis_counts=occurrences(pair[1], args.hotword),
                )
            if args.backend == "mlx":
                metrics.update(
                    mlx_cache_limit_mib=args.mlx_cache_mib,
                    peak_active_mib=round(mx.get_peak_memory() / 1024**2, 1),
                    end_cache_mib=round(mx.get_cache_memory() / 1024**2, 1),
                )
            if baseline is None:
                baseline = pair
            if current.overlap_ms:
                metrics["evictions"] = sum(row["evicted_audio"] > 0 for row in rows)
                metrics["max_audio_tokens"] = max(
                    row["cached_audio"] + row["replayed_audio"] + row["encoded_audio"]
                    for row in rows
                )
                metrics["eviction_p50_ms"] = statistics.median(
                    [row["compute_ms"] for row in rows if row["evicted_audio"]] or [0]
                )
            if label != args.profiles[0] and (
                current.segment_ms != base_config.segment_ms
                or current.overlap_ms != base_config.overlap_ms
            ):
                metrics.pop("changed_steps", None)  # incomparable per-segment snapshots
            metrics.update(
                model=model.name,
                config=asdict(current),
                wall_s=round(elapsed, 3),
                source=name,
                baseline=args.profiles[0],
                profile=label,
            )
            stem = f"{name}-{label}"
            if label in TAIL_PROFILES and args.history_weight != StreamConfig.history_weight:
                stem += f"-history{args.history_weight:g}".replace(".", "_")
            file = args.out / stem
            file.with_suffix(".json").write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            with file.with_suffix(".csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            (ROOT / "data" / f"{stem}.hyp").write_text(pair[1], encoding="utf-8")
            if current.segment_ms < 600_000:
                (args.out / f"{stem}.cuts").write_text(
                    "\n".join(str(len(normalize(e.text))) for e in events if e.final) + "\n"
                )
            print(
                name,
                label,
                metrics["rtf"],
                metrics["p95_ms"],
                metrics["cer"],
                metrics["han"],
                metrics.get("changed_steps"),
                flush=True,
            )


if __name__ == "__main__":
    main()
