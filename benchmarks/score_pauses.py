"""Stress real finish() calls at fixed quiet intervals. No audio frames are removed."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from qwen_asr_streamkit import StreamConfig, load_backend
from qwen_asr_streamkit.inputs import wav_packets

if __package__:
    from .compare import accuracy, distance, normalize, occurrences, run
    from .score_manuscript import spoken
else:
    from compare import accuracy, distance, normalize, occurrences, run
    from score_manuscript import spoken

ROOT = Path(__file__).parent
TERMS = ("霍伊斯根", "慕安会", "多极化", "联合国", "多边主义", "全球南方", "北约", "人工智能")


def pauses(audio):
    """Cut once per >=500 ms quiet run, with at least 3 s between cuts."""
    size = 320
    frames = audio[: len(audio) // size * size].reshape(-1, size).astype(np.float32)
    quiet = np.mean((frames / 32768) ** 2, axis=1) < 1e-4
    changes = np.diff(quiet.astype(int), prepend=0, append=0)
    start = 0
    for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True):
        cut = int(a + 25) * size
        if b - a >= 25 and cut - start >= 48000 and len(audio) - cut >= 48000:
            yield start, cut
            start = cut
    yield start, len(audio)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    audio = np.concatenate(list(wav_packets(ROOT / "data" / "speech.wav")))
    ref = (ROOT / "data" / "speech.txt").read_text(encoding="utf-8")
    cuts = list(pauses(audio))
    folder = ROOT / "results" / "bilibili"
    folder.mkdir(parents=True, exist_ok=True)
    model = load_backend("models/Qwen3-ASR-0.6B-hf", backend="mlx", mlx_bits=8, mlx_cache_mib=128)
    base = StreamConfig(segment_ms=24000, overlap_ms=8000, window_chunks=4, profile=True)
    variants = {
        "greedy": base,
        "posterior": replace(base, rescore=True),
        "hotwords": replace(base, hotwords=TERMS, hotword_bonus=3.0),
    }
    summary, rows, greedy = [], [], []
    for name, config in variants.items():
        run(model, audio[:160000], config)
        texts = []
        for i, (start, end) in enumerate(cuts):
            events = run(model, audio[start:end], config)
            text = "".join(e.text for e in events if e.final)
            texts.append(text)
            if name == "greedy":
                greedy.append(text)
            rev = events[-1].revision
            rows.append(
                dict(
                    profile=name,
                    utterance=i,
                    start_s=start / 16000,
                    end_s=end / 16000,
                    prior_hits=sum(e.stats.prior_hits for e in events if e.stats),
                    candidates=rev.candidates if rev else 1,
                    revised=int(bool(rev and rev.changed)),
                    revision_ms=rev.compute_ms if rev else 0,
                    edits_vs_greedy=distance(normalize(greedy[i]), normalize(text)),
                    capped=sum(e.stats.limit_hit for e in events if e.stats),
                )
            )
        hyp = "".join(texts)
        group = rows[-len(cuts) :]
        raw = accuracy(ref, hyp)
        oral = accuracy(spoken(ref), spoken(hyp))
        counts = occurrences(hyp, TERMS)
        summary.append(
            dict(
                profile=name,
                endpoints=len(cuts),
                two_branches=sum(r["candidates"] == 2 for r in group),
                revised=sum(r["revised"] for r in group),
                prior_hits=sum(r["prior_hits"] for r in group),
                changed_vs_greedy=sum(bool(r["edits_vs_greedy"]) for r in group),
                capped=sum(r["capped"] for r in group),
                manuscript_edits=raw["errors"],
                diff_pct=raw["cer"],
                spoken_edits=oral["errors"],
                spoken_diff_pct=oral["cer"],
                **counts,
            )
        )
        write_csv(folder / "pauses.csv", rows)
        write_csv(folder / "pause-summary.csv", summary)
        print(summary[-1], flush=True)


if __name__ == "__main__":
    main()
