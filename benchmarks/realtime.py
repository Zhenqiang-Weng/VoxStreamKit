"""Record wall-clock ASR events against an independent 20 ms PCM packet clock."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from qwen_asr_streamkit import Stream, StreamConfig, load_backend
from qwen_asr_streamkit.inputs import PACKET, wav_packets

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def audio(name):
    return np.concatenate(list(wav_packets(DATA / f"{name}.wav")))


def clips(source="fleurs"):
    pcm = audio(source)
    labels = (DATA / f"{source}.txt").read_text(encoding="utf-8").splitlines()
    items = (ROOT / f"{source}-clips.tsv").read_text().splitlines()
    prefix = "" if source == "fleurs" else f"{source}-"
    start = 0
    for i, (item, ref) in enumerate(zip(items, labels, strict=True)):
        end = start + int(item.split("\t")[1])
        yield f"{prefix}clip{i:02d}", pcm[start:end], ref
        start = end
    if start != len(pcm):
        raise ValueError("Audio and clip manifest disagree")


def play(stream, samples, paced=True, clock=perf_counter, wait=sleep, observe=None):
    """No relative sleeps or dropping packets. Overdue packets queue on the original clock."""
    events = []
    start = clock()
    for index in range(0, len(samples), PACKET):
        packet = samples[index : index + PACKET]
        due = (index + len(packet)) / 16000
        delay = start + due - clock()
        if paced and delay > 0:
            wait(delay)
        sent = clock()
        batch = stream.feed(packet)
        returned = clock()
        for event in batch:
            events.append((event, due, sent - start, returned - start))
            if observe is not None:
                observe(event)
    sent = clock()
    batch = stream.finish()
    returned = clock()
    events.extend((e, len(samples) / 16000, sent - start, returned - start) for e in batch)
    if observe is not None:
        for event in batch:
            observe(event)
    return events


def record(model, samples, config, path, paced):
    observations = play(Stream(model, config), samples, paced)
    rows = []
    for event, due, sent, arrived in observations:
        row = dict(
            end_ms=event.end_ms,
            packet_ms=round(due * 1000, 4),
            sent_ms=round(sent * 1000, 4),
            ready_ms=round(arrived * 1000, 4),
            segment=event.segment,
            text=event.text,
            stable=event.stable_text,
            final=event.final,
            stats=asdict(event.stats) if event.stats else None,
            handoff=asdict(event.handoff) if event.handoff else None,
        )
        rows.append(row)
    output = dict(config=asdict(config), model=model.name, paced=paced, rows=rows)
    path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    timed = [r for r in rows if r["stats"]]
    delays = [r["ready_ms"] - r["end_ms"] for r in timed]
    compute = [r["stats"]["compute_ms"] for r in timed]
    handoff = sum(r["ready_ms"] - r["sent_ms"] for r in rows if r["handoff"])
    print(
        path.stem,
        f"RTF {(sum(compute) + handoff) / (len(samples) / 16):.3f}",
        f"p95 compute {np.percentile(compute, 95):.1f} ms",
        f"max lag {max(delays):.1f} ms" if paced else "unpaced",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B-hf")
    p.add_argument("--backend", choices=["mlx", "torch"], default="mlx")
    p.add_argument("--device", default="auto")
    p.add_argument("--chunks", type=int, nargs="+", default=[200, 500, 1000])
    p.add_argument("--inputs", nargs="+", default=["clips", "lecture"])
    p.add_argument("--lecture-seconds", type=int, default=90)
    p.add_argument("--tag", default="fixed")
    p.add_argument("--unpaced", action="store_true", help="For transcript comparison only")
    p.add_argument("--rollback", type=int, default=4)
    p.add_argument("--commit-ms", type=int)
    p.add_argument("--commit-policy", choices=["rollback", "agreement"], default="rollback")
    p.add_argument("--eviction", choices=["fixed", "attention"], default="fixed")
    p.add_argument("--coverage", type=float, default=0.90)
    p.add_argument("--overlap-ms", type=int, default=8000)
    args = p.parse_args()
    out = DATA / "timing" / args.tag
    out.mkdir(exist_ok=True, parents=True)
    configs = []
    for chunk in args.chunks:
        if chunk <= 0 or chunk % 20 or 4000 % chunk:
            p.error("chunk must be a whole number of packets and divide 4000 ms")
        configs.append(
            StreamConfig(
                chunk_ms=chunk,
                window_chunks=4000 // chunk,
                segment_ms=24000,
                overlap_ms=args.overlap_ms,
                rollback_tokens=args.rollback,
                commit_ms=args.commit_ms,
                commit_policy=args.commit_policy,
                eviction=args.eviction,
                attention_coverage=args.coverage,
            )
        )
    start = perf_counter()
    model = load_backend(
        args.model,
        backend=args.backend,
        device=args.device,
        mlx_bits=8 if args.backend == "mlx" else None,
        mlx_cache_mib=128,
    )
    print("Loaded", model.name, round(perf_counter() - start, 2), flush=True)
    warm = audio("narration")[:80000]
    for config in configs:
        play(Stream(model, config), warm, paced=False)
    for source in args.inputs:
        if source == "clips":
            inputs = list(clips())
        else:
            pcm = audio(source)
            if source == "lecture":
                pcm = pcm[: args.lecture_seconds * 16000]
            inputs = [(source, pcm, None)]
        for i, (name, samples, _) in enumerate(inputs):
            # Rotate order across utterances, so a particular chunk isn't always first.
            order = i % len(configs)
            for config in configs[order:] + configs[:order]:
                path = out / f"{name}-{config.chunk_ms}.json"
                record(model, samples, config, path, not args.unpaced)


if __name__ == "__main__":
    main()
