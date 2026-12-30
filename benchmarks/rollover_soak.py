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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with service(
        args.model, args.alignment, args.out / "service.log", fast_rollover=not args.baseline
    ) as (url, pid):
        run = argparse.Namespace(url=url, pid=pid, seed=args.seed, out=args.out)
        asyncio.run(soak.run(run, fixed_clock=True))
    stats, _, _, _ = analyze(args.out, args.alignment)
    print(json.dumps([stats["overall"], stats["handoff"]], indent=2))


if __name__ == "__main__":
    main()
