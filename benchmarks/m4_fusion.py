"""Pair two warm local servers on the same four real-time FLEURS streams."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from qwen_asr_streamkit.numbers_zh import format_numbers

if __package__:
    from .api_streams import health, replay
    from .compare import distance, normalize
    from .realtime import clips
    from .score_soak import timing
    from .strategy import process_memory
else:
    from api_streams import health, replay
    from compare import distance, normalize
    from realtime import clips
    from score_soak import timing
    from strategy import process_memory

DATA = [("fleurs", 0), ("fleurs2", 0), ("fleurs3", 1), ("fleurs", 7)]
OUT = Path(__file__).parent / "results" / "m4-fusion"


def corpus():
    streams = []
    for source, offset in DATA:
        group = list(clips(source))[offset : offset + 3]
        pcm = b"".join(x[1].tobytes() for x in group)
        reference = normalize("".join(x[2] for x in group))
        streams.append((pcm, reference))
    return streams


def remaining_corpus():
    """Partition the 36 remaining clips without reusing any of the original 12."""
    used = {(s, i + j) for s, i in DATA for j in range(3)}
    pool = [
        item
        for source in ("fleurs", "fleurs2", "fleurs3")
        for i, item in enumerate(clips(source))
        if (source, i) not in used
    ]
    if len(pool) != 36:
        raise ValueError("Expected 36 remaining FLEURS clips")
    groups = [pool[i : i + 9] for i in range(0, 36, 9)]
    return [
        (b"".join(x[1].tobytes() for x in group), normalize("".join(x[2] for x in group)))
        for group in groups
    ], [[x[0] for x in group] for group in groups]


async def measure(url, pid, data, stagger):
    socket = url.replace("http", "ws", 1) + "/v1/audio/stream"
    before = health(url)
    if before["active_sessions"]:
        raise ValueError("Use idle servers")
    start = perf_counter() + 0.4
    finals = [[] for _ in data]
    group = asyncio.gather(
        *[
            replay(socket, pcm, start + i * stagger / 1000, i, finals=finals[i])
            for i, (pcm, _) in enumerate(data)
        ]
    )
    memory = []
    if pid:
        while not group.done():
            memory.append(process_memory(pid)["footprint_mib"])
            await asyncio.wait([group], timeout=0.25)
    results = await group
    after = health(url)
    if after["active_sessions"]:
        raise ValueError("Streams not drained")
    events, errors, display_errors = [], 0, 0
    for lane, ((_, ref), (_, text, times, _)) in enumerate(zip(data, results, strict=True)):
        errors += distance(ref, normalize(text))
        display = "".join(format_numbers(segment) for segment in finals[lane])
        display_errors += distance(ref, normalize(display))
        events.extend(dict(lane=lane, end=i * 200, lag_ms=t) for i, t in enumerate(times, 1))
    return (
        dict(
            backend=before["backend"],
            stagger_ms=stagger,
            updates=events,
            chars=sum(len(ref) for _, ref in data),
            errors=errors,
            display_errors=display_errors,
            vector_batches=after.get("m4_vector_batches", 0) - before.get("m4_vector_batches", 0),
            tiled_batches=after.get("m4_tiled_batches", 0) - before.get("m4_tiled_batches", 0),
            forward_batches=sum(after["forward_batches"].values())
            - sum(before["forward_batches"].values()),
            peak_mib=max(memory, default=None),
        ),
        results,
    )


def compare(a, b):
    preview, confirm, final = 0, 0, 0
    for (_, text, _, events), (_, other, _, more) in zip(a, b, strict=True):
        if events.keys() != more.keys():
            raise ValueError("Different audio steps")
        for t, pair in events.items():
            if pair != more[t]:
                if t % 1000:
                    preview += 1
                else:
                    confirm += 1
        final += distance(normalize(text), normalize(other))
    return dict(changed_preview=preview, changed_confirm=confirm, final_edits=final)


def overlap_times(runs, audio_s):
    """Keep only complete chunks captured while all four inputs are active."""
    active = []
    for run in runs:
        stagger = run["stagger_ms"]
        start = (len(audio_s) - 1) * stagger
        stop = min(i * stagger + round(s * 1000) for i, s in enumerate(audio_s))
        for e in run["updates"]:
            end = e["lane"] * stagger + e["end"]
            if start + 200 <= end <= stop:
                active.append(e)
    return dict(
        **timing(active),
        preview=timing([e for e in active if e["end"] % 1000]),
        confirm=timing([e for e in active if not e["end"] % 1000]),
    )


def summarize(runs, audio_s=None):
    events = [e for r in runs for e in r["updates"]]
    chars = sum(r["chars"] for r in runs)
    errors = sum(r["errors"] for r in runs)
    result = dict(
        **timing(events),
        preview=timing([e for e in events if e["end"] % 1000]),
        confirm=timing([e for e in events if not e["end"] % 1000]),
        rollover=timing([e for e in events if e["end"] == 24200]),
        chars=chars,
        errors=errors,
        vector_batches=sum(r.get("vector_batches", 0) for r in runs),
        tiled_batches=sum(r.get("tiled_batches", 0) for r in runs),
        forward_batches=sum(r.get("forward_batches", 0) for r in runs),
        cer_pct=round(errors / chars * 100, 3),
        peak_mib=max((r["peak_mib"] for r in runs if r["peak_mib"]), default=None),
    )
    if all("display_errors" in r for r in runs):
        display_errors = sum(r["display_errors"] for r in runs)
        result.update(
            display_errors=display_errors, display_cer_pct=round(display_errors / chars * 100, 3)
        )
    if audio_s is not None:
        result["four_active"] = overlap_times(runs, audio_s)
    return result


async def main(args):
    data = corpus()
    inputs = DATA
    if args.remaining:
        data, inputs = remaining_corpus()
    servers = [(args.base, args.base_pid), (args.fused, args.fused_pid)]
    states = [health(url) for url, _ in servers]
    settings = dict(
        chunk_ms=200,
        commit_ms=1000,
        max_batch_size=4,
        batch_wait_ms=1,
        preview_cache=True,
        draft_tokens=8,
        rollback_tokens=4,
        fusion_rounds=0,
        language="zh",
        active_sessions=0,
    )
    suffixes = ("", "+m4-fused")
    if args.tiles:
        settings["mlx_prepacked"] = True
        suffixes = ("+m4-fused", "+m4-fused+tiles")
    if args.compact:
        settings.update(mlx_prepacked=True, zh_numbers=False)
        suffixes = ("+m4-fused+tiles", "+m4-fused+tiles+compact")
        if [s["sentence_guard"] for s in states] != [False, True]:
            raise ValueError("Expect sentence guard only on compact server")
    if args.out is None:
        args.out = OUT.with_name("m4-tiles") if args.tiles else OUT
        if args.compact:
            args.out = OUT.with_name("m4-compact")
        if args.remaining:
            args.out = args.out / "remaining"
    for state, suffix in zip(states, suffixes, strict=True):
        if state["backend"] != "mlx/metal/int8" + suffix or not settings.items() <= state.items():
            raise ValueError("Expected a matching pair of idle MLX INT8 servers at 200/1000 ms")
    args.out.mkdir(exist_ok=True, parents=True)
    output = args.out / "summary.json"
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    warm = [(pcm[:64000], "") for pcm, _ in data]
    for url, pid in servers:
        await measure(url, pid, warm, 100)
    runs, pairs = [], []
    offsets = (1000,) if args.remaining else (1333, 1000)
    orders = ((0, 1),) if args.remaining else ((0, 1), (1, 0))
    for stagger in offsets:
        for order in orders:
            outputs = []
            for which in order:
                run, result = await measure(*servers[which], data, stagger)
                if args.tiles and bool(which) != bool(run["tiled_batches"]):
                    raise RuntimeError("Unexpected M4 tiled projection dispatch count")
                if args.compact and (
                    not run["tiled_batches"] or bool(which) != bool(run["vector_batches"])
                ):
                    raise RuntimeError("Unexpected compact projection dispatch count")
                outputs.append(result)
                info = summarize([run])
                print(
                    stagger,
                    run["backend"],
                    "confirm P95",
                    info["confirm"]["p95_ms"],
                    {k: v for k, v in info.items() if not isinstance(v, dict)},
                    flush=True,
                )
                runs.append(run)
                path = args.out / f"run-{len(runs)}.json"
                path.write_text(json.dumps(run) + "\n")
            pairs.append(dict(stagger_ms=stagger, **compare(*outputs)))
            print("paired", pairs[-1], flush=True)
    audio_s = [len(pcm) / 32000 for pcm, _ in data]
    groups = {}
    for stagger in offsets:
        groups[stagger] = {
            s["backend"]: summarize(
                [r for r in runs if r["backend"] == s["backend"] and r["stagger_ms"] == stagger],
                audio_s,
            )
            for s in states
        }
    report = dict(
        settings=settings,
        inputs=inputs,
        sentence_guard=[s.get("sentence_guard", False) for s in states],
        audio_s=audio_s,
        pairs=pairs,
        groups=groups,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--fused", default="http://127.0.0.1:8011")
    parser.add_argument("--base-pid", type=int)
    parser.add_argument("--fused-pid", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--tiles", action="store_true", help="Compare packed M4 fusion to fusion + INT8 tiles"
    )
    modes.add_argument(
        "--compact", action="store_true", help="Compare M4 tiles to compact + sentence guard"
    )
    parser.add_argument(
        "--remaining", action="store_true", help="One aligned pair on the other 36 clips"
    )
    parser.add_argument("--out", type=Path)
    asyncio.run(main(parser.parse_args()))
