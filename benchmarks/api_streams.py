"""Paced, staggered WebSocket clients. Report client-side lag and actual LM batch sizes."""

import argparse
import asyncio
import hashlib
import json
import wave
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from websockets.asyncio.client import connect

if __package__:
    from .compare import accuracy, distance, normalize
else:
    from compare import accuracy, distance, normalize


def audio(path, seconds):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected mono 16 kHz PCM16 WAV")
        data = f.readframes(f.getnframes())
    size = int(seconds * 16000) * 2
    if not data:
        raise ValueError("Empty WAV")
    return (data * (1 + size // len(data)))[:size] if size else data


def health(base):
    with urlopen(base + "/health", timeout=5) as response:
        return json.load(response)


async def replay(url, pcm, start, index, *, finals=None):
    await asyncio.sleep(max(0, start - perf_counter() - 0.1))
    async with connect(url) as ws:
        ready = json.loads(await ws.recv())
        if ready["type"] != "ready":
            raise RuntimeError(ready)
        chunk = ready["chunk_ms"]
        epoch = max(start, perf_counter())

        async def send():
            for i in range(0, len(pcm), 640):
                packet = pcm[i : i + 640]
                due = epoch + (i + len(packet)) / 32000
                await asyncio.sleep(max(0, due - perf_counter()))
                await ws.send(packet)
            await ws.send('{"type":"finish"}')

        times = []
        outside = []
        stable = ""
        previous = ""
        revisions = 0
        updates = {}
        pieces = []
        end = 0
        sender = asyncio.create_task(send())
        try:
            async for message in ws:
                now = (perf_counter() - epoch) * 1000
                event = json.loads(message)
                if event["type"] == "done":
                    if event["duration_ms"] != len(pcm) / 32 or len(pieces) != event["segments"]:
                        raise ValueError("Incomplete result")
                    break
                if event["type"] == "error":
                    raise RuntimeError(event)
                if (
                    not event["stable_text"].startswith(stable)
                    or not event["text"].startswith(event["stable_text"])
                    or event["segment"] != len(pieces)
                    or event["limit_hit"]
                ):
                    raise ValueError("Broken segment, prefix or token budget")
                if previous and not event["text"].startswith(previous):
                    revisions += 1
                previous = event["text"]
                if event["compute_ms"] is not None and end < len(pcm) / 32:
                    end = min(end + chunk, len(pcm) / 32)
                    if end != event["end_ms"]:
                        raise ValueError("Missing audio update")
                    if end % chunk == 0:
                        times.append(now - end)
                        outside.append(now - end - event["compute_ms"])
                        updates[end] = (event["text"], event["stable_text"])
                stable = event["stable_text"]
                if event["final"]:
                    pieces.append(event["text"])
                    stable = ""
                    previous = ""
            else:
                raise RuntimeError("Missing done event")
            await sender
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
    if end != len(pcm) / 32 or not times:
        raise ValueError("No complete updates")
    if finals is not None:
        finals.extend(pieces)
    return (
        dict(
            stream=index,
            seconds=len(pcm) / 32000,
            segments=len(pieces),
            steps=len(times),
            late=sum(t > chunk for t in times),
            revisions=revisions,
            p50_ms=round(float(np.percentile(times, 50)), 2),
            p95_ms=round(float(np.percentile(times, 95)), 2),
            outside_p95_ms=round(float(np.percentile(outside, 95)), 2),
            max_ms=round(max(times), 2),
            finish_lag_ms=round(now - end, 2),
        ),
        "".join(pieces),
        times,
        updates,
    )


async def run(args):
    before = health(args.url)
    data = [audio(p, args.seconds) for p in args.wav]
    labels = []
    baselines = []
    for path, pcm in zip(args.wav, data, strict=True):
        if args.score:
            if path.stem in args.unlabeled:
                labels.append(None)
            else:
                labels.append(path.with_suffix(".txt").read_text(encoding="utf-8"))
        if args.baseline_dir:
            trace = args.baseline_dir / f"{path.stem}-draft200.json"
            baseline = json.loads(trace.read_text(encoding="utf-8"))
            if baseline["pcm_sha256"] != hashlib.sha256(pcm).hexdigest():
                raise ValueError("Serial baseline used different audio")
            baselines.append(baseline["rows"])
    url = args.url.replace("http", "ws", 1) + "/v1/audio/stream"
    start = perf_counter() + 0.3
    results = await asyncio.gather(
        *[
            replay(url, data[i % len(data)], start + i * args.stagger_ms / 1000, i)
            for i in range(args.streams)
        ]
    )
    after = health(args.url)
    for i, (stats, text, _, updates) in enumerate(results):
        if labels and labels[i % len(labels)] is not None:
            stats.update(accuracy(labels[i % len(labels)], text))
        if baselines:
            rows = baselines[i % len(baselines)]
            other = "".join(r["text"] for r in rows if r["final"])
            stats["serial_edits"] = distance(normalize(other), normalize(text))
            changed = [
                r["end_ms"]
                for r in rows
                if r["stats"] and r["end_ms"] in updates and updates[r["end_ms"]][0] != r["text"]
            ]
            stats["changed_stable"] = sum(
                updates[r["end_ms"]][1] != r["stable"]
                for r in rows
                if r["stats"] and r["end_ms"] in updates
            )
            stats["changed_confirmations"] = sum(t % after["commit_ms"] == 0 for t in changed)
            stats["changed_previews"] = len(changed) - stats["changed_confirmations"]
    times = [t for _, _, samples, _ in results for t in samples]
    confirm, preview = [], []
    for _, _, samples, _ in results:
        for i, t in enumerate(samples, 1):
            (preview if i * after["chunk_ms"] % after["commit_ms"] else confirm).append(t)
    batches = {
        n: c - before["forward_batches"].get(n, 0)
        for n, c in after["forward_batches"].items()
        if c > before["forward_batches"].get(n, 0)
    }
    print(
        json.dumps(
            dict(
                backend=after["backend"],
                stagger_ms=args.stagger_ms,
                chunk_ms=after["chunk_ms"],
                commit_ms=after["commit_ms"],
                max_batch_size=after["max_batch_size"],
                batch_wait_ms=after["batch_wait_ms"],
                fusion_rounds=after["fusion_rounds"],
                preview_cache=after.get("preview_cache", False),
                priority_steps=after.get("priority_steps", 0) - before.get("priority_steps", 0),
                preview_p95_ms=round(float(np.percentile(preview, 95)), 2) if preview else None,
                confirm_p95_ms=round(float(np.percentile(confirm, 95)), 2) if confirm else None,
                encoder_batches={
                    n: c - before.get("encoder_batches", {}).get(n, 0)
                    for n, c in after.get("encoder_batches", {}).items()
                    if c > before.get("encoder_batches", {}).get(n, 0)
                },
                steps=len(times),
                late=sum(t > after["chunk_ms"] for t in times),
                p50_ms=round(float(np.percentile(times, 50)), 2),
                p95_ms=round(float(np.percentile(times, 95)), 2),
                p99_ms=round(float(np.percentile(times, 99)), 2),
                streams=[r[0] for r in results],
                forward_batches=batches,
                mixed_batches=after["mixed_prefill_decode_batches"]
                - before["mixed_prefill_decode_batches"],
                live_after=after["active_sessions"],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.show_text:
        for stats, text, _, _ in results:
            print(stats["stream"], text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", nargs="+", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--streams", type=int, default=2)
    p.add_argument("--stagger-ms", type=int, default=1000)
    p.add_argument("--seconds", type=float, default=0, help="Trim or repeat each input")
    p.add_argument("--show-text", action="store_true")
    p.add_argument("--score", action="store_true", help="Use same-stem .txt reference transcripts")
    p.add_argument("--unlabeled", action="append", default=[], help="Skip CER for a WAV stem")
    p.add_argument("--baseline-dir", type=Path, help="Compare with serial *-draft200.json traces")
    args = p.parse_args()
    if args.streams < 1 or args.stagger_ms < 0 or args.seconds < 0:
        p.error("Use positive streams and nonnegative start delay and duration")
    if args.seconds and (args.score or args.baseline_dir):
        p.error("Score full recordings only")
    asyncio.run(run(args))
