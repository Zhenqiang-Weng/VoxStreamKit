"""Paired hotword/endpoint tests. All utterances use the same dictionary, including controls."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from compare import accuracy, distance, normalize, run, summarize

from qwen_asr_streamkit import StreamConfig, load_backend
from qwen_asr_streamkit.inputs import wav_packets

ROOT = Path(__file__).parent


def load(name):
    return np.concatenate(list(wav_packets(ROOT / "data" / f"{name}.wav")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true", help="Evaluate stronger term bonuses")
    parser.add_argument("--no-history", action="store_true", help="Omit previous-step bias")
    parser.add_argument("--terms-only", action="store_true", help="Only score short utterances")
    args = parser.parse_args()
    sweep = args.sweep
    model = load_backend("models/Qwen3-ASR-0.6B-hf", backend="mlx", mlx_bits=8, mlx_cache_mib=128)
    folder = ROOT / "results" / "tail"
    if args.no_history:
        folder = folder / "no-history"
    if sweep:
        folder = folder / "sweep"
    folder.mkdir(exist_ok=True, parents=True)
    terms = [
        row.split("\t") for row in (ROOT / "hotwords.tsv").read_text(encoding="utf-8").splitlines()
    ]
    dictionary = tuple(w for w, _ in terms if w)
    base = StreamConfig(segment_ms=24000, overlap_ms=8000, window_chunks=4, profile=True)
    if args.no_history:
        base = replace(base, history_weight=0)
    configs = {
        "greedy": base,
        "posterior": replace(base, rescore=True),
        "hotwords": replace(base, hotwords=dictionary),
    }
    if sweep:
        configs = {str(b): replace(base, hotwords=dictionary, hotword_bonus=b) for b in [3.0, 4.5]}
    rows = []
    for profile, config in configs.items():
        for i, (word, ref) in enumerate(terms):
            events = run(model, load("term" + str(i)), config)
            last = events[-1]
            rows.append(
                dict(
                    profile=profile,
                    reference=ref,
                    text=last.text,
                    word=word,
                    hit=int(bool(word) and word in last.text),
                    unexpected=sum(w in last.text and w not in ref for w in dictionary),
                    edits=accuracy(ref, last.text)["errors"],
                    chars=len(normalize(ref)),
                    prior_hits=sum(e.stats.prior_hits for e in events if e.stats),
                    branches=last.revision.candidates if last.revision else 1,
                    revised=int(bool(last.revision and last.revision.changed)),
                )
            )
        with (folder / "terms.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(
            profile,
            "correct terms",
            sum(r["hit"] for r in rows if r["profile"] == profile),
            flush=True,
        )
    if args.terms_only:
        return
    long = []
    for name in ["fleurs", "narration"]:
        audio = load(name)
        ref = (ROOT / "data" / (name + ".txt")).read_text(encoding="utf-8")
        baseline = None
        for label, config in configs.items():
            events = run(model, audio, config)
            metrics, _, pair = summarize(events, ref, baseline)
            if sweep:
                original = (ROOT / "data" / (name + "-rolling24.hyp")).read_text(encoding="utf-8")
                metrics["final_edits"] = distance(normalize(original), normalize(pair[1]))
            elif baseline is None:
                baseline = pair
            long.append(
                dict(
                    profile=label,
                    source=name,
                    errors=metrics["cer"]["errors"],
                    cer=metrics["cer"]["cer"],
                    han_cer=metrics["han"]["cer"],
                    rtf=metrics["rtf"],
                    p95_ms=metrics["p95_ms"],
                    prior_hits=sum(e.stats.prior_hits for e in events if e.stats),
                    revised=sum(bool(e.revision and e.revision.changed) for e in events),
                    unexpected=sum(w in pair[1] and w not in ref for w in dictionary),
                    final_edits=metrics.get("final_edits", 0),
                )
            )
            with (folder / "long.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=long[0].keys())
                writer.writeheader()
                writer.writerows(long)
            print(long[-1], flush=True)


if __name__ == "__main__":
    main()
