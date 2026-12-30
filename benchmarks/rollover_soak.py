"""Run one fixed-clock M4 rollover test on a private WebSocket service."""

import argparse
import asyncio
import json
from pathlib import Path

from . import soak
from .alignment_soak import service
from .score_alignment_soak import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-mlx-int8"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--alignment", choices=("lexical", "attention"), default="lexical")
    parser.add_argument("--baseline", action="store_true", help="Disable fast rollover")
    parser.add_argument("--trace-latency", action="store_true")
    parser.add_argument("--m4-experimental", action="store_true")
    parser.add_argument("--m4-ring", action="store_true")
    parser.add_argument("--trace-gc", action="store_true", help="Log server GC pauses >= 1 ms")
    parser.add_argument(
        "--latency-guard", nargs="?", const="adaptive", choices=("adaptive", "strict")
    )
    parser.add_argument("--mlx-wired-mib", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with service(
        args.model,
        args.alignment,
        args.out / "service.log",
        fast_rollover=not args.baseline,
        trace_latency=args.trace_latency,
        trace_gc=args.trace_gc,
        m4_experimental=args.m4_experimental,
        m4_ring=args.m4_ring,
        latency_guard=args.latency_guard,
        mlx_wired_mib=args.mlx_wired_mib,
    ) as (url, pid):
        run = argparse.Namespace(url=url, pid=pid, seed=args.seed, out=args.out)
        asyncio.run(soak.run(run, fixed_clock=True, trace_gc=args.trace_gc))
    stats, _, _, _ = analyze(args.out, args.alignment)
    print(json.dumps([stats["overall"], stats["handoff"]], indent=2))


if __name__ == "__main__":
    main()
