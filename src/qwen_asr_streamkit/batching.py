"""Continuous LM batching. The event loop owns admission, one worker owns all model state."""

import asyncio
import logging
from collections import Counter, OrderedDict
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from .decoding import AudioRequest, Backend, LMRequest
from .latency import RoundTiming
from .stream import SAMPLE_RATE, Event, Stream, StreamConfig


class BusyError(RuntimeError):
    """The server's bounded set of live streams is full."""


@dataclass
class _Job:
    session: "Session"
    pcm: np.ndarray | None
    future: asyncio.Future
    steps: Generator | None = None
    request: AudioRequest | LMRequest | None = None
    result: list[Event] | None = None
    error: Exception | None = None
    arrived: float = field(default_factory=perf_counter)
    timing: RoundTiming | None = None
    rollover: bool = False
    prepare: bool = False
    prepare_by: float = float("inf")

    def advance(self, value=None):
        self.request = None
        try:
            self.request = self.steps.send(value)
        except StopIteration as done:
            self.result = done.value
        except Exception as exc:
            self.error = exc


class Session:
    """One admitted audio source. At most one chunk per session may be pending."""

    def __init__(self, engine, config):
        self.engine = engine
        self.config = config
        self.pending = None
        self.closed = False
        self.dispatched = False
        self.timing = None
        self.next_due = 0.0
        self.background_time = 0.0

    async def _submit(self, pcm, received_at=None):
        if self.closed or self.pending is not None:
            raise RuntimeError("Session is closed or already decoding")
        future = asyncio.get_running_loop().create_future()
        self.pending = future
        job = _Job(self, pcm, future)
        if received_at is not None:
            if self.engine.trace_latency:
                job.timing = RoundTiming(received_at, job.arrived)
            if self.engine.latency_guard:
                job.arrived = received_at
                self.next_due = received_at + self.config.chunk_ms / 1000
        self.timing = job.timing
        self.engine.enqueue(job)
        try:
            return await future
        except BaseException:
            self.close()
            raise
        finally:
            self.pending = None

    async def feed(self, samples: np.ndarray, *, received_at=None) -> list[Event]:
        if len(samples) > self.config.chunk_ms * SAMPLE_RATE // 1000:
            raise ValueError("Submit at most one audio chunk at a time")
        return await self._submit(samples, received_at)

    async def finish(self) -> list[Event]:
        try:
            return await self._submit(None)
        finally:
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.pending is not None:
            self.pending.cancel()
        self.engine.release(self)


class DynamicBatcher:
    """Schedule at LM boundaries, not per recording or per audio chunk."""

    def __init__(
        self,
        loader: Callable[[], Backend],
        config: StreamConfig,
        *,
        max_batch_size=4,
        max_sessions=8,
        wait_ms=3.0,
        warmup=True,
        trace_latency=False,
        latency_guard=None,
    ):
        if min(max_batch_size, max_sessions) < 1 or not 0 <= wait_ms <= 100:
            raise ValueError("Use positive batch/session limits and a wait of 0 to 100 ms")
        self.loader = loader
        self.config = config
        self.max_batch_size = max_batch_size
        self.max_sessions = max_sessions
        self.wait_ms = wait_ms
        self.warmup = warmup
        self.trace_latency = trace_latency
        if latency_guard not in (None, "strict", "adaptive"):
            raise ValueError("Choose strict or adaptive latency protection")
        self.latency_guard = latency_guard
        self.urgent_after = 0.65 * config.chunk_ms / 1000
        self.last_preparation = None
        self.prepare_budget = 0.030
        self.deferred_preparations = 0
        self.deadline_preparations = 0
        self.foreground_tokens = 0
        self.queue: OrderedDict[Session, _Job] = OrderedDict()
        self.preparations: OrderedDict[Session, float] = OrderedDict()
        self.prepared_tokens = 0
        self.preparation_failures = 0
        self.available = asyncio.Event()
        self.sessions: set[Session] = set()
        self.streams: dict[Session, Stream] = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        self.task = None
        self.histogram = Counter()
        self.encoder_histogram = Counter()
        self.mixed = 0
        self.priority_steps = 0
        self.consecutive_priority = 0
        self.name = ""

    def _load(self):
        self.model = self.loader()
        if self.max_batch_size > 1 and not hasattr(self.model, "forward_batch"):
            raise ValueError("This backend needs --max-batch-size 1")
        if self.warmup:
            stream = Stream(self.model, self.config)
            stream.feed(np.zeros(self.config.chunk_ms * SAMPLE_RATE // 1000, np.float32))
            stream.finish()
        return self.model.name

    async def __aenter__(self):
        try:
            self.name = await asyncio.get_running_loop().run_in_executor(self.pool, self._load)
            self.task = asyncio.create_task(self._schedule())
            return self
        except BaseException:
            self.pool.shutdown()
            raise

    def _unload(self):
        self.streams.clear()
        self.model = None

    async def __aexit__(self, *args):
        for session in list(self.sessions):
            session.close()
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        finally:
            await asyncio.get_running_loop().run_in_executor(self.pool, self._unload)
            self.pool.shutdown()

    def open(self, fusion_rounds: int | None = None) -> Session:
        if self.task is None or self.task.done() or len(self.sessions) >= self.max_sessions:
            raise BusyError("No free ASR session")
        cfg = self.config
        if fusion_rounds is not None:
            cfg = replace(
                cfg,
                fusion_rounds=fusion_rounds,
                preview_cache=cfg.preview_cache and not fusion_rounds,
            )
        session = Session(self, cfg)
        self.sessions.add(session)
        return session

    def release(self, session: Session):
        self.sessions.discard(session)
        self.queue.pop(session, None)
        self.preparations.pop(session, None)
        # Serialized with forward passes, including an in-flight cancelled request.
        if session.dispatched:
            self.pool.submit(self.streams.pop, session, None)

    def enqueue(self, job: _Job):
        self.queue[job.session] = job
        self.available.set()

    def metrics(self):
        return dict(
            active_sessions=len(self.sessions),
            max_sessions=self.max_sessions,
            max_batch_size=self.max_batch_size,
            batch_wait_ms=self.wait_ms,
            forward_batches=dict(sorted(self.histogram.items())),
            encoder_batches=dict(sorted(self.encoder_histogram.items())),
            mixed_prefill_decode_batches=self.mixed,
            priority_steps=self.priority_steps,
            prepared_audio_tokens=self.prepared_tokens,
            preparation_failures=self.preparation_failures,
            latency_guard=bool(self.latency_guard),
            guard_policy=self.latency_guard,
            deadline_preparations=self.deadline_preparations,
            trace_latency=self.trace_latency,
            deferred_preparations=self.deferred_preparations,
            foreground_audio_tokens=self.foreground_tokens,
        )

    def _step(self, jobs):
        # Only this worker touches the Stream objects. Advance each generator
        # to the next LM boundary, allowing its neighbours to finish on any step.
        start = perf_counter()
        batch_rebuild = 0.0
        for job in jobs:
            if job.session.closed:
                continue
            if job.steps is None:
                try:
                    if job.session not in self.streams:
                        self.streams[job.session] = Stream(self.model, job.session.config)
                    stream = self.streams[job.session]
                    job.rollover = job.pcm is not None and stream.rollover_due
                    if job.rollover:
                        if job.timing:
                            job.timing.background = job.session.background_time
                        job.session.background_time = 0.0
                        if self.latency_guard:
                            # Finish a missed idle slot independently of the new LM prefill.
                            n, duration = self._prepare(job.session)
                            batch_rebuild += duration
                            self.foreground_tokens += n
                            if job.timing:
                                job.timing.rebuilt_tokens = n
                                job.timing.rebuild = duration
                    job.steps = (
                        stream.finish_steps() if job.pcm is None else stream.feed_steps(job.pcm)
                    )
                    job.advance()
                except Exception as exc:
                    job.error = exc
        # A continuation can share the LM call with a newly encoded stream.
        # None of the current decode-only jobs depends on successful encoding.
        encoding = [j for j in jobs if isinstance(j.request, AudioRequest) and not j.session.closed]
        if encoding:
            self._forward(encoding, self.model.encode_batch)
        ready = [j for j in jobs if isinstance(j.request, LMRequest) and not j.session.closed]
        mixed = len({j.request.audio is None for j in ready}) > 1
        if ready:
            self._forward(ready, getattr(self.model, "forward_batch", None))
        for job in jobs:
            if job.session.config.fast_rollover and job.result and not job.session.closed:
                event = job.result[-1]
                cfg = job.session.config
                if not event.final and event.end_ms % (cfg.chunk_ms * cfg.window_chunks) == 0:
                    stream = self.streams[job.session]
                    job.prepare = bool(stream.sealed_overlap)
                    if stream.rollover_due and job.session.next_due:
                        job.prepare_by = job.session.next_due
        if self.trace_latency:
            end = perf_counter()
            for job in jobs:
                if job.timing:
                    job.timing.step(start, end, batch_rebuild, self.last_preparation)
        return len(ready), mixed, len(encoding)

    def _forward(self, ready, batched):
        requests = [j.request for j in ready]
        try:
            if len(requests) == 1 and not isinstance(requests[0], AudioRequest):
                values = [requests[0].run(self.model)]
            else:
                values = batched(requests)
            if len(values) != len(requests):
                raise RuntimeError("Unexpected number of model predictions")
        except Exception as exc:
            # A failed forward may already have modified these specific caches.
            for job in ready:
                job.error = exc
        else:
            for job, value in zip(ready, values, strict=True):
                if not job.session.closed:
                    job.advance(value)

    def _prepare(self, session):
        stream = self.streams.get(session)
        start = perf_counter()
        try:
            tokens = stream.prepare_overlap() if stream and not session.closed else 0
        except Exception:
            self.preparation_failures += 1
            logging.getLogger(__name__).exception("Overlap prefill failed, using replay")
            return 0, perf_counter() - start
        return tokens, perf_counter() - start if tokens else 0.0

    async def _wait_for_input(self):
        # Give the sender a chance to submit any chunk already buffered behind
        # the last result. Only defer until the earliest predicted arrival.
        await asyncio.sleep(0)
        if self.queue or not self.preparations:
            return
        now = perf_counter()
        due = min((s.next_due for s in self.sessions if s.next_due > now), default=None)
        if due and due - now < self.prepare_budget:
            if self.latency_guard == "adaptive":
                # Deferring behind a fresh batch can leave too little time before
                # this stream rolls. Reserve the last idle slot for that overlap.
                deadline = min(self.preparations.values())
                if deadline <= due + self.urgent_after + self.prepare_budget:
                    self.deadline_preparations += 1
                    return
            self.deferred_preparations += 1
            self.available.clear()
            try:
                async with asyncio.timeout(due - now + 0.002):
                    await self.available.wait()
            except TimeoutError:
                pass

    async def _schedule(self):
        loop = asyncio.get_running_loop()
        while True:
            if not self.queue:
                if self.preparations:
                    # Only one stream per idle slot. Check for arrivals between windows.
                    if self.latency_guard:
                        await self._wait_for_input()
                        if self.queue or not self.preparations:
                            continue
                    if self.latency_guard == "adaptive":
                        session = min(self.preparations, key=self.preparations.__getitem__)
                        del self.preparations[session]
                    else:
                        session, _ = self.preparations.popitem(last=False)
                    start = perf_counter()
                    n, duration = await loop.run_in_executor(self.pool, self._prepare, session)
                    self.last_preparation = start, perf_counter()
                    session.background_time += duration
                    self.prepared_tokens += n
                    if n:
                        estimate = min(self.config.chunk_ms / 2000, duration * 1.25)
                        self.prepare_budget = 0.75 * self.prepare_budget + 0.25 * estimate
                    continue
                self.available.clear()
                await self.available.wait()
            await self._dispatch()

    async def _coalesce(self):
        # Count from arrival, not dispatch. Stop waiting as soon as the batch fills.
        deadline = next(iter(self.queue.values())).arrived + self.wait_ms / 1000
        while self.queue and len(self.queue) < min(self.max_batch_size, len(self.sessions)):
            if any(job.steps is not None for job in self.queue.values()):
                return
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return
            self.available.clear()
            try:
                async with asyncio.timeout(remaining):
                    await self.available.wait()
            except TimeoutError:
                return

    def _take_jobs(self):
        # Avoid charging a nearly finished update for a whole new prefill. Bound
        # priority to two token steps so even long utterances cannot starve arrivals.
        if (
            self.max_batch_size > 1
            and self.consecutive_priority < 2
            and any(j.steps is None for j in self.queue.values())
        ):
            threshold = perf_counter() - self.urgent_after
            overdue_input = self.latency_guard and any(
                j.steps is None and j.arrived <= threshold for j in self.queue.values()
            )
            urgent = [
                j
                for j in self.queue.values()
                if j.steps is not None
                and not overdue_input
                and (j.rollover or j.arrived <= threshold)
                and not j.future.done()
            ][: self.max_batch_size]
            if urgent:
                if self.config.fast_rollover and len(urgent) < self.max_batch_size:
                    # Fill spare decode lanes without adding a fresh encoder/prefill pass.
                    selected = {j.session for j in urgent}
                    others = [
                        j
                        for j in self.queue.values()
                        if j.steps is not None and j.session not in selected and not j.future.done()
                    ]
                    urgent.extend(others[: self.max_batch_size - len(urgent)])
                self.priority_steps += 1
                self.consecutive_priority += 1
                for job in urgent:
                    self.queue.pop(job.session)
                return urgent
        self.consecutive_priority = 0
        jobs = []
        while self.queue and len(jobs) < self.max_batch_size:
            _, job = self.queue.popitem(last=False)
            if not job.future.done():
                job.session.dispatched = True
                jobs.append(job)
        return jobs

    async def _dispatch(self):
        if self.wait_ms and self.queue:
            await self._coalesce()
        jobs = self._take_jobs()
        if not jobs:
            return
        try:
            loop = asyncio.get_running_loop()
            size, mixed, encoders = await loop.run_in_executor(self.pool, self._step, jobs)
            if encoders:
                self.encoder_histogram[encoders] += 1
            if size:
                self.histogram[size] += 1
                self.mixed += int(mixed)
        except Exception as exc:
            for job in jobs:
                job.error = exc
        for job in jobs:
            if job.future.done():
                continue
            if job.rollover:
                self.preparations.pop(job.session, None)
            if job.error is not None:
                job.future.set_exception(job.error)
            elif job.result is not None:
                if job.prepare:
                    self.preparations[job.session] = job.prepare_by
                job.future.set_result(job.result)
            else:
                # New arrivals and older deferred streams are already ahead.
                self.enqueue(job)
