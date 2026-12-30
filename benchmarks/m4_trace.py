"""Attribute confirmation latency inside one real-time M4 batcher, without WebSocket I/O."""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from qwen_asr_streamkit import load_backend
from qwen_asr_streamkit.batching import DynamicBatcher
from qwen_asr_streamkit.server import DEFAULT_CONFIG

if __package__:
    from .m4_fusion import corpus
    from .score_soak import timing
else:
    from m4_fusion import corpus
    from score_soak import timing


class TimedBatcher(DynamicBatcher):
    """The first dispatch includes audio encoding and verification of the previous draft."""

    def _step(self, jobs):
        first = [j.session for j in jobs if j.steps is None]
        start = perf_counter()
        result = super()._step(jobs)
        end = perf_counter()
        for session in first:
            session.first_dispatch = start, end
        return result


async def replay(engine, pcm, start, lane):
    await asyncio.sleep(max(0, start - 0.1 - perf_counter()))
    session = engine.open()
    samples = np.frombuffer(pcm, dtype="<i2")
    records = []
    try:
        for i in range(0, len(samples), 3200):
            block = samples[i : i + 3200]
            due = start + (i + len(block)) / 16000
            await asyncio.sleep(max(0, due - perf_counter()))
            events = await session.feed(block)
            received = perf_counter()
            if len(block) != 3200 or (i + 3200) % 16000:
                continue
            event = events[-1]
            stats = event.stats
            if event.end_ms != (i + 3200) / 16 or stats.limit_hit:
                raise RuntimeError("Invalid confirmation")
            begin, ready = session.first_dispatch
            records.append(
                dict(
                    lane=lane,
                    end=int(event.end_ms),
                    lag_ms=(received - due) * 1000,
                    wait_ms=(begin - due) * 1000,
                    first_ms=(ready - begin) * 1000,
                    rest_ms=(received - ready) * 1000,
                    continuations=stats.generated_tokens - stats.accepted_tokens,
                )
            )
        await session.finish()
    finally:
        session.close()
    return records


async def measure(engine, data, stagger):
    start = perf_counter() + 0.25
    rows = await asyncio.gather(
        *[replay(engine, pcm, start + i * stagger / 1000, i) for i, (pcm, _) in enumerate(data)]
    )
    events = [e for lane in rows for e in lane]
    late = [e for e in events if e["lag_ms"] > 200]
    stages = ("wait_ms", "first_ms", "rest_ms")
    return dict(
        **timing(events),
        late_means_ms={k: round(float(np.mean([e[k] for e in late])), 2) for k in stages}
        if late
        else {},
        late_with_continuations=sum(e["continuations"] > 0 for e in late),
        late_before_continuations=sum(e["first_ms"] + e["wait_ms"] > 200 for e in late),
        records=events,
    )


async def main(args):
    def load():
        return load_backend(
            args.model, backend="mlx", mlx_cache_mib=128, mlx_bits=8, m4_int8_tiles=True
        )

    config = replace(DEFAULT_CONFIG, preview_cache=True)
    data = corpus()
    results = {}
    async with TimedBatcher(load, config, max_batch_size=4, wait_ms=1) as engine:
        await measure(engine, [(pcm[:64000], "") for pcm, _ in data], 100)
        for stagger in (1333, 1000):
            result = await measure(engine, data, stagger)
            print(stagger, {k: v for k, v in result.items() if k != "records"}, flush=True)
            results[stagger] = result
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-ASR-0.6B-mlx-int8")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / "results" / "m4-tiles" / "trace.json"
    )
    asyncio.run(main(parser.parse_args()))
