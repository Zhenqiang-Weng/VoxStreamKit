import asyncio
from threading import Event, get_ident

import numpy as np
import pytest

from voxstreamkit.batching import BusyError, DynamicBatcher
from voxstreamkit.decoding import LMRequest, batch_predictions
from voxstreamkit.stream import StreamConfig

CONFIG = StreamConfig(chunk_ms=200, commit_ms=1000)


def pcm(c):
    return np.full(3200, ord(c), dtype=np.int16)


def test_ring_confirmation_priority_uses_the_same_clock_as_the_encoder(echo):
    echo.m4_ring = True

    async def run():
        async with DynamicBatcher(
            lambda: echo, CONFIG, warmup=False, latency_guard="adaptive"
        ) as engine:
            mic = engine.open(silence_ms=1000)
            silence = np.zeros(3200, dtype=np.int16)
            voice = np.full(3200, 1024, dtype=np.int16)
            for _ in range(4):
                (ack,) = await mic.feed(silence)
                assert ack.idle and not mic.next_confirm
            for i in range(5):
                (event,) = await mic.feed(voice)
                assert event.turn_ms == (i + 1) * 200
                assert mic.next_confirm == (i == 3)
            for _ in range(5):
                (event,) = await mic.feed(silence)
            assert event.endpoint and not mic.next_confirm
            await mic.finish()

    asyncio.run(run())


def test_gpu_activity_covers_asr_dispatch_and_releases_after_the_last_step(echo):
    from time import perf_counter

    states = []

    async def run():
        async with DynamicBatcher(
            lambda: echo, CONFIG, warmup=False, latency_guard="adaptive"
        ) as engine:
            engine.asr_activity = lambda busy, due: states.append((busy, due))
            session = engine.open()
            start = perf_counter()
            await session.feed(pcm("A"), received_at=start)
            assert (True, 0) in states
            assert states[-1] == (False, start + 0.2)
            await session.finish()
            assert not states[-1][0]

    asyncio.run(run())


def test_new_stream_joins_a_decode_and_exits_early(echo):
    entered, release = Event(), Event()
    original = echo.forward

    def block_first(*args):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(*args)

    echo.forward = block_first

    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, warmup=False) as engine:
            a = engine.open()
            early = asyncio.create_task(a.feed(pcm("A")))
            assert await asyncio.to_thread(entered.wait, 5)
            try:
                with pytest.raises(RuntimeError, match="already decoding"):
                    await a.feed(pcm("X"))
                b = engine.open()
                late = asyncio.create_task(b.feed(pcm("B")))
                await asyncio.sleep(0)
                assert list(engine.queue) == [b]
            finally:
                release.set()
            assert (await late)[0].text == "B"
            assert (await b.finish())[0].text == "B"
            assert (await early)[0].text == "AAAAA"
            assert engine.metrics()["active_sessions"] == 1
            assert (await a.finish())[0].text == "AAAAA"
            assert engine.metrics()["mixed_prefill_decode_batches"] == 1
            assert engine.metrics()["forward_batches"] == {1: 4, 2: 2}
            assert len(echo.threads) == 1 and get_ident() not in echo.threads
        assert not engine.streams and not engine.sessions

    asyncio.run(run())


def test_cancel_mid_batch_and_refill_slot(echo):
    entered, release = Event(), Event()
    original = echo.forward_batch

    def block_batch(requests):
        entered.set()
        assert release.wait(5)
        return original(requests)

    echo.forward_batch = block_batch

    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, max_sessions=2, warmup=False) as engine:
            a, b = engine.open(), engine.open()
            with pytest.raises(BusyError):
                engine.open()
            first = asyncio.create_task(a.feed(pcm("A")))
            second = asyncio.create_task(b.feed(pcm("B")))
            assert await asyncio.to_thread(entered.wait, 5)
            try:
                a.close()
                a.close()
                with pytest.raises(asyncio.CancelledError):
                    await first
                # Cancel queued work before the same slot is reused.
                abandoned = engine.open()
                waiting = asyncio.create_task(abandoned.feed(pcm("X")))
                await asyncio.sleep(0)
                abandoned.close()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
                assert not engine.queue
                c = engine.open()
                third = asyncio.create_task(c.feed(pcm("C")))
                await asyncio.sleep(0)
            finally:
                release.set()
            assert (await second)[0].text == "B"
            assert (await third)[0].text == "C"
            assert echo.inputs == [3200] * 3
            assert echo.batches == [(False, False), (False, True)]
            assert not a.pending and a.closed
            await asyncio.gather(b.finish(), c.finish())
            assert not engine.sessions

    asyncio.run(run())


def test_failure_retires_only_affected_jobs_and_frees_capacity(echo):
    def fail(_):
        raise ValueError("bad prediction")

    echo.forward_batch = fail

    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, max_batch_size=2, warmup=False) as engine:
            a, b, c = (engine.open() for _ in range(3))
            errors = await asyncio.gather(
                a.feed(pcm("A")), b.feed(pcm("B")), c.feed(pcm("C")), return_exceptions=True
            )
            assert all(isinstance(err, ValueError) for err in errors[:2])
            assert errors[2][0].text == "C"
            assert engine.sessions == {c}
            assert (await c.finish())[0].final
            d = engine.open()
            assert (await d.feed(pcm("D")))[0].text == "D"

    asyncio.run(run())


def test_serial_mode_and_limits(echo):
    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, max_batch_size=1, warmup=False) as engine:
            a, b = engine.open(), engine.open()
            with pytest.raises(ValueError):
                await a.feed(np.zeros(3201))
            assert await b.finish() == []
            assert (await a.feed(pcm("X")))[0].text == "X"
            assert not echo.batches
        assert a.closed and b.closed
        with pytest.raises(BusyError):
            engine.open()

    asyncio.run(run())
    for limits in ({"max_batch_size": 0}, {"max_sessions": 0}, {"wait_ms": -1}):
        with pytest.raises(ValueError):
            DynamicBatcher(lambda: echo, CONFIG, **limits)


def test_top_k_neighbour_does_not_change_greedy_tie_breaking():
    greedy = LMRequest([], (), None, (1,))
    verify = LMRequest([], (), None, (2,), draft=(3,), top_k=2)
    ranked = ((10, -0.5), (11, -0.5))
    result = batch_predictions(
        [greedy, verify], None, lambda _: [11, 10, 11], lambda _, k: (ranked,) * 3
    )
    assert result == [11, (ranked, ranked)]


def test_encoder_batch_isolated_from_continuations(echo):
    sizes = []

    def encode(requests):
        sizes.append(len(requests))
        return [r.run(echo) for r in requests]

    echo.encode_batch = encode

    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, max_batch_size=2, warmup=False) as engine:
            a, b, c = engine.open(), engine.open(), engine.open()
            results = await asyncio.gather(a.feed(pcm("A")), b.feed(pcm("B")), c.feed(pcm("C")))
            assert [r[0].text for r in results] == ["AAAAA", "B", "C"]
            assert sizes == [2, 1]
            assert engine.metrics()["encoder_batches"] == {1: 1, 2: 1}
            assert engine.metrics()["mixed_prefill_decode_batches"] >= 1

    asyncio.run(run())


@pytest.mark.parametrize("fail", [False, True])
def test_overlap_prefill_stays_on_model_worker_and_recovers_from_failure(echo, fail):
    cfg = StreamConfig(chunk_ms=200, segment_ms=600, overlap_ms=400, fast_rollover=True)
    prepared = []

    def prefill(cache, head, audio):
        prepared.append((get_ident(), tuple(head), int(audio[0, 0])))
        cache.extend((*head, *audio[:, 0]))
        if fail and len(prepared) == 2:
            raise RuntimeError("partially written cache")

    echo.prefill_audio_kv = prefill

    async def run():
        async with DynamicBatcher(lambda: echo, cfg, wait_ms=0, warmup=False) as engine:
            s = engine.open()
            for block in "BCD":
                await s.feed(pcm(block))
            boundary, first = await s.feed(pcm("E"))
            assert boundary.handoff.prepared_audio == (0 if fail else 2)
            assert first.stats.replayed_audio == (2 if fail else 0)
            assert first.text == "E"
            assert prepared[:2] == [
                (next(iter(echo.threads)), (1,), ord("C")),
                (next(iter(echo.threads)), (), ord("D")),
            ]
            assert len(echo.threads) == 1
            assert engine.metrics()["preparation_failures"] == int(fail)
            s.close()
            assert not engine.preparations

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "experimental", "prepared"),
    [("adaptive", True, 0), ("adaptive", False, 1), ("strict", True, 1)],
)
def test_missed_background_slot_preserves_every_audio_token(echo, mode, experimental, prepared):
    echo.m4_experimental = experimental
    cfg = StreamConfig(chunk_ms=200, segment_ms=400, overlap_ms=200, fast_rollover=True)
    echo.prefill_audio_kv = lambda c, head, audio: c.extend((*head, *audio[:, 0]))

    async def run():
        async with DynamicBatcher(
            lambda: echo, cfg, wait_ms=0, warmup=False, latency_guard=mode
        ) as engine:
            # Simulate a busy worker. No background slot became available.
            async def skip_idle():
                engine.preparations.clear()

            engine._wait_for_input = skip_idle
            session = engine.open()
            await session.feed(pcm("B"))
            await session.feed(pcm("C"))
            assert session.next_rollover
            boundary, first = await session.feed(pcm("D"))
            assert boundary.handoff.prepared_audio == prepared
            assert first.stats.replayed_audio == 1 - prepared
            assert first.text == "D"
            assert engine.streams[session]._decoder.cache == [1, ord("C"), ord("D")]
            assert engine.foreground_tokens == prepared
        assert engine.loop_timer is None

    asyncio.run(run())


def test_close_during_background_prefill_does_not_share_cache_with_new_stream(echo):
    cfg = StreamConfig(chunk_ms=200, segment_ms=400, overlap_ms=200, fast_rollover=True)
    entered, release = Event(), Event()

    def prefill(cache, head, audio):
        entered.set()
        assert release.wait(5)
        cache.extend((*head, *audio[:, 0]))

    echo.prefill_audio_kv = prefill

    async def run():
        async with DynamicBatcher(
            lambda: echo, cfg, max_sessions=1, wait_ms=0, warmup=False
        ) as engine:
            first = engine.open()
            await first.feed(pcm("B"))
            await first.feed(pcm("C"))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                first.close()
                new = engine.open()
            finally:
                release.set()
            (event,) = await new.feed(pcm("D"))
            assert event.text == "D" and event.stats.cached_audio == 0
            assert first not in engine.streams

    asyncio.run(run())


@pytest.mark.parametrize("rollover", [False, True])
def test_urgent_continuation_cannot_keep_skipping_new_streams(echo, rollover):
    from voxstreamkit.batching import _Job

    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, wait_ms=0, warmup=False) as engine:
            first, later = engine.open(), engine.open()
            loop = asyncio.get_running_loop()
            active = _Job(first, pcm("A"), loop.create_future(), steps=iter(()), rollover=rollover)
            if not rollover:
                active.arrived = -1
            new = _Job(later, pcm("B"), loop.create_future())
            engine.enqueue(new)
            for _ in range(2):
                engine.enqueue(active)
                assert engine._take_jobs() == [active]
            engine.enqueue(active)
            assert engine._take_jobs() == [new, active]
            assert engine.metrics()["priority_steps"] == 2

    asyncio.run(run())


def test_latency_guard_includes_backlogged_input_in_urgent_batch(echo):
    from voxstreamkit.batching import _Job

    async def run():
        async with DynamicBatcher(
            lambda: echo, CONFIG, warmup=False, latency_guard="adaptive"
        ) as engine:
            a, b = engine.open(), engine.open()
            loop = asyncio.get_running_loop()
            old = _Job(a, pcm("B"), loop.create_future(), arrived=-1)
            rolling = _Job(b, pcm("C"), loop.create_future(), steps=iter(()), rollover=True)
            engine.enqueue(old)
            engine.enqueue(rolling)
            assert engine._take_jobs() == [old, rolling]
            assert engine.priority_steps == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "experimental", "active_ms", "waiting_ms", "closing", "incoming_rollover", "priority"),
    [
        ("strict", True, 90, 2, False, False, 0),
        ("adaptive", False, 71, 2, False, False, 0),
        ("adaptive", False, 140, 2, False, False, 2),
        ("adaptive", True, 69, 2, False, False, 0),
        ("adaptive", True, 71, 2, False, False, 5),
        ("adaptive", True, 45, 2, True, False, 5),
        ("adaptive", True, 140, 65, False, False, 5),
        ("adaptive", True, 140, 81, False, False, 0),
        ("adaptive", True, 140, 2, True, True, 0),
    ],
)
def test_adaptive_decode_budget(
    echo,
    monkeypatch,
    mode,
    experimental,
    active_ms,
    waiting_ms,
    closing,
    incoming_rollover,
    priority,
):
    import voxstreamkit.batching as batching

    echo.m4_experimental = experimental

    async def run():
        async with DynamicBatcher(lambda: echo, CONFIG, warmup=False, latency_guard=mode) as engine:
            a, b = engine.open(), engine.open()
            b.next_rollover = incoming_rollover
            loop = asyncio.get_running_loop()
            monkeypatch.setattr(batching, "perf_counter", lambda: 10)
            active = batching._Job(
                a,
                pcm("A"),
                loop.create_future(),
                arrived=10 - active_ms / 1000,
                steps=iter(()),
                closing_window=closing,
            )
            waiting = batching._Job(
                b, pcm("B"), loop.create_future(), arrived=10 - waiting_ms / 1000
            )
            engine.enqueue(waiting)
            for _ in range(priority):
                engine.enqueue(active)
                assert engine._take_jobs() == [active]
            engine.enqueue(active)
            assert engine._take_jobs() == [waiting, active]
            assert engine.priority_steps == priority
            assert engine.consecutive_priority == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("heavy", "age", "wait", "priority", "confirm"),
    [
        (False, 45, 1, 0, False),
        (True, 45, 1, 4, False),
        (True, 40, 45, 0, False),
        (True, 100, 51, 0, False),
        (False, 80, 2, 4, False),
        (True, 124, 65, 6, True),
        (True, 124, 81, 0, True),
    ],
)
def test_ring_protects_short_decode_without_starving_prefill(
    echo, monkeypatch, heavy, age, wait, priority, confirm
):
    import voxstreamkit.batching as batching

    echo.m4_ring = True

    async def run():
        async with DynamicBatcher(
            lambda: echo, CONFIG, warmup=False, latency_guard="adaptive"
        ) as engine:
            a, b = engine.open(), engine.open()
            b.next_confirm = heavy
            a.next_confirm = confirm
            loop = asyncio.get_running_loop()
            monkeypatch.setattr(batching, "perf_counter", lambda: 10)
            active = batching._Job(
                a, pcm("A"), loop.create_future(), arrived=10 - age / 1000, steps=iter(())
            )
            waiting = batching._Job(b, pcm("B"), loop.create_future(), arrived=10 - wait / 1000)
            engine.enqueue(waiting)
            for _ in range(priority):
                engine.enqueue(active)
                assert engine._take_jobs() == [active]
            engine.enqueue(active)
            assert engine._take_jobs() == [waiting, active]
            assert engine.protected_steps == (priority if heavy else 0)
            assert engine.priority_steps == priority

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "deadline", "reserved"),
    [
        ("strict", 10.1, False),
        ("adaptive", 10.1, True),
        ("adaptive", 10.01, False),
        ("adaptive", float("inf"), False),
    ],
)
def test_only_a_near_rollover_can_reserve_the_last_idle_slot(
    echo, monkeypatch, mode, deadline, reserved
):
    import voxstreamkit.batching as batching

    echo.m4_experimental = True

    async def run():
        async with DynamicBatcher(
            lambda: echo,
            CONFIG,
            warmup=False,
            latency_guard=mode,
        ) as engine:
            await asyncio.sleep(0)
            preparing, peer = engine.open(), engine.open()
            monkeypatch.setattr(batching, "perf_counter", lambda: 10)
            peer.next_due = 10.003
            engine.preparations[preparing] = deadline
            await engine._wait_for_input()
            assert engine.deadline_preparations == int(reserved)
            assert engine.deferred_preparations == int(not reserved)
            peer.close()
            preparing.close()
            assert not engine.preparations

    asyncio.run(run())
