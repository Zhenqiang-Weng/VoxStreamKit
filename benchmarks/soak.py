"""Ten real minutes on four local ASR sockets with paired speech and random turnover."""

import argparse
import asyncio
import csv
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from websockets.asyncio.client import connect

if __package__:
    from .api_streams import health
    from .compare import distance, normalize
    from .realtime import clips
    from .strategy import process_memory
else:
    from api_streams import health
    from compare import distance, normalize
    from realtime import clips
    from strategy import process_memory

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "m4-soak"
SECONDS = 600
RATE = 16000
PACKET = 320
SAMPLE_S = 0.25


@dataclass(frozen=True)
class Case:
    ids: tuple[int, ...]
    mode: str = "finish"
    seconds: float = 0
    until: float = 0


def corpus():
    return [c for src in ("fleurs", "fleurs2", "fleurs3") for c in clips(src)]


def plan(data, seed):
    """Every 5 min each labeled clip occurs twice, in matched multi-clip sessions."""
    rng = random.Random(seed)
    lanes = []
    for _ in range(2):
        ids = list(range(len(data)))
        for _ in range(1000):
            rng.shuffle(ids)
            halves = ids[:24], ids[24:]
            if all(252 <= sum(len(data[i][1]) for i in h) / RATE <= 266 for h in halves):
                break
        else:
            raise ValueError("Expected the three 16-clip FLEURS streams")
        for half in halves:
            lane = len(lanes)
            groups = []
            while half:
                size = (12, 7, 5, 4)[lane] if not groups else rng.randint(1, 4)
                groups.append(Case(tuple(half[:size])))
                half = half[size:]
            # Two mid-sentence exits per half. Keep the scored material identical.
            for mode in ("cancel", "disconnect"):
                groups.append(Case(tuple(rng.sample(ids, 4)), mode, rng.uniform(6, 11)))
            rng.shuffle(groups)
            mode = rng.choice(("cancel", "disconnect"))
            bridge = Case(tuple(rng.sample(ids, 10)), mode, until=300 + rng.uniform(2, 6))
            tail = Case(
                tuple(rng.sample(ids, 10)), rng.choice(("cancel", "disconnect")), until=SECONDS
            )
            lanes.append((rng.uniform(0.01, 0.18) if lane else 0, groups, bridge, tail))
    return lanes


def elapsed(t0):
    return round(1000 * (perf_counter() - t0), 3)


@dataclass
class FirstCharacter:
    """Track when the first alphanumeric character last changed, including retractions."""

    char: str = ""
    since_ms: float = 0
    end_ms: float = 0
    locked: bool = False

    def observe(self, meta, event, received_ms):
        if self.locked:
            return
        first = normalize(event["text"])[:1]
        if first != self.char:
            self.char = first
            self.since_ms = received_ms
            self.end_ms = event["end_ms"]
        if first and event["type"] == "final":
            # Later segment text is appended and cannot revise this first word.
            self.locked = True
            meta["retained_first_ms"] = self.since_ms
            meta["retained_first_end_ms"] = self.end_ms


def transport_times(event, due, sent_ms, now):
    """Only meaningful on a shared host using the same perf_counter clock."""
    if "timing" not in event:
        return {}
    trace = event["timing"].copy()
    inbound = (trace.pop("received_s") - due) * 1000 - sent_ms
    outbound = (now - trace.pop("sending_s")) * 1000
    if min(inbound, outbound) < -0.001:
        raise ValueError("Tracing needs a common monotonic clock on one host")
    return dict(
        **trace,
        ingress_ms=round(inbound, 4),
        return_ms=round(outbound, 4),
        replayed_audio=event["replayed_audio"],
        retry_tokens=event.get("retry_tokens", 0),
        retry_accepted=event.get("retry_accepted", 0),
    )


async def session(url, t0, data, case, meta, updates, transcripts, handoffs, scheduled=None):
    raw = b"".join(data[i][1].tobytes() for i in case.ids)
    meta["open_ms"] = elapsed(t0)
    async with connect(url, open_timeout=5, close_timeout=3, compression=None) as ws:
        ready = json.loads(await asyncio.wait_for(ws.recv(), 5))
        if ready.get("type") != "ready" or (ready["chunk_ms"], ready["commit_ms"]) != (200, 1000):
            raise RuntimeError(f"Bad session settings: {ready}")
        epoch = perf_counter()
        if scheduled is not None:
            meta["ready_ms"] = elapsed(t0)
            meta["scheduled_ms"] = round(scheduled * 1000, 3)
            epoch = t0 + scheduled
            await asyncio.sleep(max(0, epoch - perf_counter()))
        meta["start_ms"] = elapsed(t0) if scheduled is not None else round((epoch - t0) * 1000, 3)
        if case.mode != "finish":
            length = case.seconds or (
                case.until - scheduled if scheduled is not None else t0 + case.until - epoch
            )
            if not 0 < length <= len(raw) / (2 * RATE):
                raise ValueError("Missed scheduled exit or insufficient PCM")
            raw = raw[: 2 * int(length * RATE)]
        duration = len(raw) / 32
        meta["audio_ms"] = duration
        meta["expected"] = int(duration // 200)
        sent = {}

        async def send():
            worst = 0.0
            for i in range(0, len(raw), PACKET * 2):
                data_bytes = raw[i : i + PACKET * 2]
                end = (i + len(data_bytes)) / 32
                due = epoch + end / 1000
                await asyncio.sleep(max(0, due - perf_counter()))
                late = 1000 * (perf_counter() - due)
                worst = max(late, worst)
                if end % 200 == 0:
                    sent[int(end)] = round(late, 3)
                await ws.send(data_bytes)
            meta["max_send_lag_ms"] = round(worst, 3)
            meta["stop_ms"] = elapsed(t0)
            if case.mode == "disconnect":
                # Close the transport without sending an ASR finish or cancel message.
                await ws.close()
            else:
                await ws.send(json.dumps({"type": case.mode}))

        async def receive():
            stable = ""
            onset = FirstCharacter()
            pieces = []
            terminal = ""
            last = 0
            async for message in ws:
                now = perf_counter()
                event = json.loads(message)
                kind = event["type"]
                if kind == "error":
                    raise RuntimeError(event["detail"])
                if kind in ("done", "cancelled"):
                    terminal = kind
                    meta["ack_ms"] = elapsed(t0)
                    if kind == "done":
                        meta["finish_lag_ms"] = round((now - epoch) * 1000 - duration, 3)
                        if event["duration_ms"] != duration or len(pieces) != event["segments"]:
                            raise ValueError("Incomplete transcript")
                    continue
                if terminal or kind not in ("partial", "final") or event["segment"] != len(pieces):
                    raise ValueError("Out-of-order event")
                if not (
                    event["stable_text"].startswith(stable)
                    and event["text"].startswith(event["stable_text"])
                ):
                    raise ValueError("Committed prefix changed")
                stable = event["stable_text"]
                # Same wall clock as the PCM schedule. Include the first
                # audio chunk, leading silence, inference and transport.
                if "first_text_ms" not in meta and event["text"].strip():
                    meta["first_text_ms"] = round((now - epoch) * 1000, 3)
                    meta["first_text_end_ms"] = event["end_ms"]
                if "first_stable_ms" not in meta and stable.strip():
                    meta["first_stable_ms"] = round((now - epoch) * 1000, 3)
                if not onset.locked:
                    onset.observe(meta, event, round((now - epoch) * 1000, 3))
                end = event["end_ms"]
                meta["capped"] += int(event["limit_hit"])
                if event["compute_ms"] is not None and end > last:
                    if end != min(last + 200, duration):
                        raise ValueError("Skipped audio interval")
                    last = end
                    if end % 200 == 0:
                        meta["steps"] += 1
                        due = epoch + end / 1000
                        updates.append(
                            dict(
                                session=meta["session"],
                                lane=meta["lane"],
                                due_ms=round((due - t0) * 1000, 3),
                                end_ms=int(end),
                                lag_ms=round((now - due) * 1000, 3),
                                send_lag_ms=sent[int(end)],
                                compute_ms=event["compute_ms"],
                                confirm=int(end % 1000 == 0),
                                **transport_times(event, due, sent[int(end)], now),
                            )
                        )
                if kind == "final":
                    if h := event.get("handoff"):
                        a = h.get("alignment") or {}
                        handoffs.append(
                            dict(
                                session=meta["session"],
                                lane=meta["lane"],
                                ordinal=meta["ordinal"],
                                end_ms=int(end),
                                segment=event["segment"],
                                compute_ms=h["compute_ms"],
                                kept=h["retained_windows"],
                                prepared_audio=h.get("prepared_audio", 0),
                                cut=h["dropped_text_tokens"],
                                reason=a.get("reason", "lexical"),
                                cached=a.get("cached", False),
                                audio_cut=a.get("audio_cut"),
                                lexical_cut=a.get("lexical_cut"),
                            )
                        )
                    pieces.append(event["text"])
                    stable = ""
            if terminal != {"finish": "done", "cancel": "cancelled", "disconnect": ""}[case.mode]:
                raise ValueError("Unexpected WebSocket termination")
            if case.mode == "finish":
                if last != duration or meta["steps"] != meta["expected"]:
                    raise ValueError("Missing result on finished audio")
                text = normalize("".join(pieces))
                ref = normalize("".join(data[i][2] for i in case.ids))
                if onset.char != text[:1]:
                    raise ValueError("Inconsistent first character across segments")
                meta["first_matches_reference"] = bool(text and text[:1] == ref[:1])
                meta.update(chars=len(ref), segments=len(pieces))
                transcripts[meta["session"]] = (case.ids, ref, text)

        async with asyncio.timeout(duration / 1000 + 30):
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(send())
                tasks.create_task(receive())
    meta["closed_ms"] = elapsed(t0)
    meta["ok"] = True


def score(sessions, transcripts):
    # Keep edit distance off the real-time packet clock. Never export transcripts.
    first = {}
    for meta in sessions:
        if not meta["ok"] or meta["mode"] != "finish":
            continue
        ids, ref, text = transcripts[meta["session"]]
        meta["errors"] = distance(ref, text)
        meta["normalized_digest"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = (meta["lane"], ids)
        if key in first:
            meta["paired_edits"] = distance(first[key], text)
        else:
            first[key] = text


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


async def run(args, *, fixed_clock=False, trace_gc=False):
    data = corpus()
    lanes = plan(data, args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        raise FileExistsError(f"Select a fresh output directory: {out}")
    before = health(args.url)
    if (before["active_sessions"], before["chunk_ms"], before["commit_ms"]) != (0, 200, 1000):
        raise ValueError("Run on an idle service at 200/1000 ms")
    url = args.url.replace("http", "ws", 1) + "/v1/audio/stream"
    samples, updates, sessions, transcripts = [], [], [], {}
    handoffs = []
    memory = process_memory(args.pid)
    info = dict(seed=args.seed, seconds=SECONDS, interval_s=SAMPLE_S, before=before, idle=memory)
    if fixed_clock:
        info["fixed_clock"] = True
    save(out / "run.json", info)
    save(
        out / "plan.json",
        [
            dict(
                start_s=start,
                repeated=[asdict(g) for g in groups],
                bridge=asdict(bridge),
                tail=asdict(tail),
            )
            for start, groups, bridge, tail in lanes
        ],
    )
    print(
        "Start",
        before["backend"],
        "idle",
        memory,
        "planned",
        [2 * len(item[1]) + 2 for item in lanes],
        flush=True,
    )
    t0 = perf_counter() + 0.25

    async def lane_loop(lane, delay, groups, bridge, tail):
        scheduled = delay if fixed_clock else None
        if not fixed_clock:
            await asyncio.sleep(max(0, t0 + delay - perf_counter()))
        cases = [*groups, bridge, *groups, tail]
        for ordinal, case in enumerate(cases):
            if perf_counter() >= t0 + SECONDS:
                break
            meta = dict(
                session=len(sessions),
                lane=lane,
                ordinal=ordinal,
                half=1 if ordinal < len(groups) else 2 if ordinal > len(groups) else 0,
                mode=case.mode,
                steps=0,
                capped=0,
                ok=False,
            )
            sessions.append(meta)
            try:
                await session(url, t0, data, case, meta, updates, transcripts, handoffs, scheduled)
            except Exception as exc:
                meta["failure"] = type(exc).__name__
                meta["closed_ms"] = elapsed(t0)
                print("Failed session", meta["session"], repr(exc), flush=True)
            if fixed_clock:
                # Keep the PCM clocks identical between runs, even after slower finalization.
                scheduled += meta["audio_ms"] / 1000 + (0.30 if case.mode == "finish" else 0.08)

    async def monitor():
        for i in range(int(SECONDS / SAMPLE_S) + 1):
            await asyncio.sleep(max(0, t0 + i * SAMPLE_S - perf_counter()))
            row = dict(t_ms=elapsed(t0), **process_memory(args.pid))
            samples.append(row)
            if i % 20 == 0:
                status = await asyncio.to_thread(health, args.url)
                row["active"] = status["active_sessions"]
            if i and i % 120 == 0:
                lag = [s["lag_ms"] for s in updates if s["due_ms"] > row["t_ms"] - 30000]
                closed = [s for s in sessions if s["ok"]]
                if i % 240 == 0:
                    write_rows(out / "memory.csv", samples)
                    write_rows(out / "sessions.csv", closed)
                    write_rows(out / "handoffs.csv", handoffs)
                    if fixed_clock:
                        write_rows(out / "updates.csv", updates)
                print(
                    f"{i * SAMPLE_S:.0f}s closed={len(closed)} updates={len(updates)}",
                    "p95_30s",
                    round(float(np.percentile(lag, 95)), 1) if lag else None,
                    "late_total",
                    sum(s["lag_ms"] > 200 for s in updates),
                    "scored",
                    sum(s["mode"] == "finish" for s in closed),
                    "failures",
                    sum("failure" in s for s in sessions),
                    row,
                    flush=True,
                )

    try:
        await asyncio.gather(monitor(), *(lane_loop(i, *item) for i, item in enumerate(lanes)))
        info["drained_ms"] = elapsed(t0)
        info["at_drain"] = process_memory(args.pid)
        await asyncio.sleep(5)
        info["after"] = await asyncio.to_thread(health, args.url)
        info["idle_after_5s"] = process_memory(args.pid)
    finally:
        score(sessions, transcripts)
        write_rows(out / "sessions.csv", sessions)
        write_rows(out / "updates.csv", updates)
        write_rows(out / "handoffs.csv", handoffs)
        write_rows(out / "memory.csv", samples)
        save(out / "run.json", info)
    if trace_gc:
        from .gc_probe import extract

        extract(out, t0)
    if (
        any(not m["ok"] for m in sessions)
        or info["after"]["active_sessions"]
        or len(sessions) != sum(2 * len(g) + 2 for _, g, _, _ in lanes)
    ):
        raise RuntimeError("Run incomplete, inspect sessions.csv")
    print("Complete", info["idle_after_5s"], flush=True)
    return {
        (s["lane"], s["ordinal"]): transcripts[s["session"]]
        for s in sessions
        if s["mode"] == "finish"
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--pid", type=int, required=True, help="Local macOS ASR server PID")
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--out", type=Path, default=OUT)
    asyncio.run(run(p.parse_args()))
