"""Continuous LM batching. The event loop owns admission, one worker owns all model state."""

import asyncio
import logging
from collections import Counter, OrderedDict
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from time import monotonic

import numpy as np

from .decoding import AudioRequest, Backend, LMRequest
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
    arrived: float = field(default_factory=monotonic)
    rollover: bool = False
    prepare: bool = False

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

    async def _submit(self, pcm):
        if self.closed or self.pending is not None:
            raise RuntimeError("Session is closed or already decoding")
        future = asyncio.get_running_loop().create_future()
        self.pending = future
        self.engine.enqueue(_Job(self, pcm, future))
        try:
            return await future
        except BaseException:
            self.close()
            raise
        finally:
            self.pending = None

    async def feed(self, samples: np.ndarray) -> list[Event]:
        if len(samples) > self.config.chunk_ms * SAMPLE_RATE // 1000:
            raise ValueError("Submit at most one audio chunk at a time")
        return await self._submit(samples)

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
    ):
        if min(max_batch_size, max_sessions) < 1 or not 0 <= wait_ms <= 100:
            raise ValueError("Use positive batch/session limits and a wait of 0 to 100 ms")
        self.loader = loader
        self.config = config
        self.max_batch_size = max_batch_size
        self.max_sessions = max_sessions
        self.wait_ms = wait_ms
        self.warmup = warmup
        self.queue: OrderedDict[Session, _Job] = OrderedDict()
        self.preparations: OrderedDict[Session, None] = OrderedDict()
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
        )

    def _step(self, jobs):
        # Only this worker touches the Stream objects. Advance each generator
        # to the next LM boundary, allowing its neighbours to finish on any step.
        for job in jobs:
            if job.session.closed:
                continue
            if job.steps is None:
                try:
                    if job.session not in self.streams:
                        self.streams[job.session] = Stream(self.model, job.session.config)
                    stream = self.streams[job.session]
                    job.rollover = job.pcm is not None and stream.rollover_due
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
                    job.prepare = bool(self.streams[job.session].sealed_overlap)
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
        return stream.prepare_overlap() if stream and not session.closed else 0

    async def _schedule(self):
        loop = asyncio.get_running_loop()
        while True:
            if not self.queue:
                if self.preparations:
                    # Only one stream per idle slot. Check for arrivals between windows.
                    session, _ = self.preparations.popitem(last=False)
                    try:
                        self.prepared_tokens += await loop.run_in_executor(
                            self.pool, self._prepare, session
                        )
                    except Exception:
                        self.preparation_failures += 1
                        logging.getLogger(__name__).exception(
                            "Overlap prefill failed, using replay"
                        )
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
            remaining = deadline - monotonic()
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
            threshold = monotonic() - 0.65 * self.config.chunk_ms / 1000
            urgent = [
                j
                for j in self.queue.values()
                if j.steps is not None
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
            if job.error is not None:
                job.future.set_exception(job.error)
            elif job.result is not None:
                if job.prepare:
                    self.preparations[job.session] = None
                job.future.set_result(job.result)
            else:
                # New arrivals and older deferred streams are already ahead.
                self.enqueue(job)
