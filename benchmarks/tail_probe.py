"""Replay the first 82 seconds of the original four-lane clock with timing enabled."""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from . import soak
from .alignment_soak import service
from .api_streams import health

STOP = 82.0


async def probe(url, out):
    data = soak.corpus()
    plan = soak.plan(data, 20261229)
    updates, handoffs, transcripts = [], [], {}
    before = health(url)
    ws = url.replace("http", "ws", 1) + "/v1/audio/stream"
    t0 = perf_counter() + 0.25

    async def lane(n, scheduled, cases):
        for ordinal, case in enumerate(cases):
            if scheduled >= STOP:
                break
            if scheduled + sum(len(data[i][1]) for i in case.ids) / soak.RATE > STOP:
                if case.mode == "finish" or scheduled + case.seconds > STOP:
                    case = soak.Case(case.ids, "cancel", until=STOP)
            meta = dict(session=n * 100 + ordinal, lane=n, ordinal=ordinal, steps=0, capped=0)
            await soak.session(ws, t0, data, case, meta, updates, transcripts, handoffs, scheduled)
            scheduled += meta["audio_ms"] / 1000 + (0.30 if case.mode == "finish" else 0.08)

    await asyncio.gather(*(lane(i, start, group) for i, (start, group, _, _) in enumerate(plan)))
    soak.write_rows(out / "updates.csv", updates)
    soak.write_rows(out / "handoffs.csv", handoffs)
    soak.save(out / "run.json", dict(seconds=STOP, before=before, after=health(url)))
    print(len(updates), "rounds", len(handoffs), "handoffs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-mlx-int8"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m4-experimental", action="store_true")
    parser.add_argument("--m4-ring", action="store_true")
    parser.add_argument(
        "--latency-guard", nargs="?", const="adaptive", choices=("adaptive", "strict")
    )
    parser.add_argument("--mlx-wired-mib", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with service(
        args.model,
        "lexical",
        args.out / "service.log",
        fast_rollover=True,
        trace_latency=True,
        m4_experimental=args.m4_experimental,
        m4_ring=args.m4_ring,
        latency_guard=args.latency_guard,
        mlx_wired_mib=args.mlx_wired_mib,
    ) as (url, _):
        asyncio.run(probe(url, args.out))
