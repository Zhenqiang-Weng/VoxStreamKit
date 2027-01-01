"""Check the first inference deadlines after fresh native process launches."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from . import soak
from .api_streams import health
from .native_soak import BINARY, MODEL, service
from .score_native_soak import distribution, timing
from .strategy import process_memory


async def burst(url, data, lanes, *, aligned):
    uri = url.replace("http://", "ws://") + "/v1/audio/stream"
    start = perf_counter() + 0.25
    updates = []
    async with asyncio.TaskGroup() as tasks:
        for lane, (delay, groups, _, _) in enumerate(lanes):
            case = soak.Case(groups[0].ids, "cancel", seconds=2.1)
            meta = dict(session=lane, lane=lane, mode=case.mode, ordinal=0, steps=0, capped=0)
            tasks.create_task(
                soak.session(
                    uri,
                    start,
                    data,
                    case,
                    meta,
                    updates,
                    {},
                    [],
                    0 if aligned else delay,
                )
            )
    first = [r for r in updates if r["end_ms"] == 200]
    if len(first) != 4 or len({r["lane"] for r in first}) != 4:
        raise RuntimeError("Missing first response")
    return first, updates


def launch(args, data, lanes, name, binary, trial):
    log = args.out / f"{name}-{trial}.log"
    start = perf_counter()
    with service(log, binary=binary, model=args.model) as (url, pid):
        ready = soak.elapsed(start)
        status = health(url)
        memory = process_memory(pid)
        first, updates = asyncio.run(burst(url, data, lanes, aligned=args.aligned))
        final = health(url)
        if final["active_sessions"] or final["failed_requests"]:
            raise RuntimeError("Leaked session or inference failure")
        return dict(
            launch=trial,
            startup_ms=status.get("startup_ms"),
            ready_poll_ms=ready,
            idle_footprint_mib=memory["footprint_mib"],
            first_round_ms=[r["lag_ms"] for r in sorted(first, key=lambda r: r["lane"])],
            rounds=timing(updates),
        )


def run(args):
    data = soak.corpus()
    lanes = soak.plan(data, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    programs = [("native", args.binary)]
    if args.baseline:
        programs.append(("baseline", args.baseline))
    output = dict(aligned=args.aligned, seed=args.seed, order=[])
    for name, _ in programs:
        output[name] = dict(launches=[])
    for trial in range(args.trials):
        # Alternate order within each pair, always one server at a time.
        for name, binary in programs:
            item = launch(args, data, lanes, name, binary, trial)
            output["order"].append(name)
            output[name]["launches"].append(item)
            print(name, json.dumps(item), flush=True)
        programs.reverse()
    for name, _ in programs:
        launches = output[name]["launches"]
        first = timing({"lag_ms": v} for s in launches for v in s["first_round_ms"])
        output[name].update(
            first=first,
            ready_poll=distribution(s["ready_poll_ms"] for s in launches),
        )
        print(name, first)
    soak.save(args.out / "startup.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--baseline", type=Path, help="Alternate with a second native binary")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--aligned", action="store_true", help="Start all four PCM clocks together")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    run(args)


if __name__ == "__main__":
    main()
