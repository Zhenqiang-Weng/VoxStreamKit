"""Recheck a late block by replaying the four original final connections in real time."""

import argparse
import asyncio
import math
from pathlib import Path
from time import perf_counter

from . import soak
from .native_soak import BINARY, MODEL, health, service
from .score_native_soak import settings, timing
from .score_soak import rows
from .score_tail_soak import account


def final_connections(plan, sessions):
    """Retain clock offsets and the complete audio prefix of each final connection."""
    if len(plan) != 4:
        raise ValueError("Expected a four-lane clock")
    result = []
    for lane, spec in enumerate(plan):
        ordinal = 2 * len(spec["repeated"]) + 1
        matches = [s for s in sessions if s["lane"] == lane and s["ordinal"] == ordinal]
        tail = spec["tail"]
        if len(matches) != 1 or tail["mode"] not in ("cancel", "disconnect"):
            raise ValueError("Missing final connection")
        s = matches[0]
        end = s["scheduled_ms"] + s["audio_ms"]
        if s["mode"] != tail["mode"] or abs(end - 1000 * tail["until"]) > 0.064:
            raise ValueError("Mismatched end time or disconnect mode")
        # The capture contains an exact sample count but rounds the start
        # time to a microsecond. Do not truncate the last sample twice.
        duration = math.nextafter(s["audio_ms"] / 1000, math.inf)
        case = soak.Case(tuple(tail["ids"]), tail["mode"], seconds=duration)
        result.append((s, case))
    return result


async def replay(url, data, connections):
    origin = min(s["scheduled_ms"] for s, _ in connections)
    endpoint = url.replace("http://", "ws://") + "/v1/audio/stream"
    updates = []
    t0 = perf_counter() + 0.3

    async def send(s, case):
        delay = (s["scheduled_ms"] - origin) / 1000
        await asyncio.sleep(max(0, t0 + delay - 0.2 - perf_counter()))
        meta = {k: s[k] for k in ("lane", "ordinal", "session", "mode")}
        meta.update(steps=0, capped=0)
        await soak.session(endpoint, t0, data, case, meta, updates, {}, [], delay)
        if meta["audio_ms"] != s["audio_ms"] or meta["capped"] or meta["ready_ms"] > delay * 1000:
            raise ValueError("Late connection, truncated generation or incorrect PCM length")

    async with asyncio.TaskGroup() as group:
        for s, case in connections:
            group.create_task(send(s, case))
    for row in updates:
        row.update(account(row))
        row["due_ms"] = round(row["due_ms"] + origin, 3)
    return updates


def locate(updates, lane, end_ms):
    matches = [r for r in updates if r["lane"] == lane and r["end_ms"] == end_ms]
    if len(matches) != 1:
        raise ValueError("Target block missing or duplicated")
    return matches[0]


async def measure(url, args, connections, target):
    data = soak.corpus()
    blocks, focus = [], []
    for i in range(1, args.repeats + 1):
        run = await replay(url, data, connections)
        for row in run:
            row["repeat"] = i
            s = connections[row["lane"]][0]
            if abs(row["due_ms"] - s["scheduled_ms"] - row["end_ms"]) > 0.002:
                raise ValueError("Audio clock shifted")
        chosen = locate(run, args.lane, args.end_ms)
        if abs(chosen["due_ms"] - target["due_ms"]) > 0.002:
            raise ValueError("Audio clock shifted")
        focus.append(chosen)
        blocks.extend(run)
        print(i, "target", chosen["lag_ms"], "ms", timing(run), flush=True)
    # A peer that closed the socket without a cancel frame may still be
    # releasing its slot when the client task returns.
    deadline = perf_counter() + 2
    status = health(url)
    while status["active_sessions"] and perf_counter() < deadline:
        await asyncio.sleep(0.02)
        status = health(url)
    if status["failed_requests"] or status["active_sessions"]:
        raise ValueError("Inference failure or leaked connection")
    soak.write_rows(args.out / "updates.csv", blocks)
    soak.save(
        args.out / "summary.json",
        dict(
            repeats=args.repeats,
            all_returns=timing(blocks),
            slowest_return=max(blocks, key=lambda r: r["lag_ms"]),
            original={k: target[k] for k in ("lane", "end_ms", "due_ms", "lag_ms", "compute_ms")},
            target=timing(focus),
            samples=focus,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--lane", type=int, choices=range(4), required=True)
    parser.add_argument("--end-ms", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats <= 0 or args.end_ms <= 0 or args.end_ms % 200:
        parser.error("Specify a positive repeat count and a complete 200 ms block")
    config, plan = settings(args.source)
    if (config["chunk_ms"], config["commit_ms"], config["max_batch_size"]) != (200, 1000, 4):
        parser.error("Expected the 200/1000 ms four-lane workload")
    connections = final_connections(plan, rows(args.source / "sessions.csv"))
    capture = rows(args.source / "updates.csv")
    session = connections[args.lane][0]["session"]
    target = locate([r for r in capture if r["session"] == session], args.lane, args.end_ms)
    args.out.mkdir(parents=True, exist_ok=False)
    with service(
        args.out / "service.log",
        binary=args.binary,
        model=args.model,
        sessions=config["max_sessions"],
        wait_ms=config["batch_wait_ms"],
        wired_mib=config["mlx_wired_mib"],
        extra=("--trace-latency",),
    ) as (url, _):
        asyncio.run(measure(url, args, connections, target))


if __name__ == "__main__":
    main()
