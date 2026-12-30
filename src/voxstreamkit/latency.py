"""Optional WebSocket timing on the host's perf_counter clock, in seconds internally."""

from dataclasses import dataclass


@dataclass
class RoundTiming:
    received: float
    submitted: float
    started: float = 0.0
    finished: float = 0.0
    requeue: float = 0.0
    prefill: float = 0.0
    decode: float = 0.0
    steps: int = 0
    background: float = 0.0
    blocked: float = 0.0
    rebuild: float = 0.0
    rebuilt_tokens: int = 0
    peer_rebuild: float = 0.0
    worker_cpu: float = 0.0
    mixed_decode: float = 0.0
    mixed_steps: int = 0
    long_mixed_steps: int = 0
    long_mixed_decode: float = 0.0

    def step(
        self, start, end, batch_rebuild, last_preparation, *, cpu=0.0, mixed=False, long_mixed=False
    ):
        # Each stream experiences the wall time of the shared batch. Do not
        # divide by batch size or add overlapping GPU and CPU timers.
        self.worker_cpu += cpu
        if not self.steps:
            self.started = start
            self.prefill = end - start - batch_rebuild
            self.peer_rebuild = batch_rebuild - self.rebuild
            if last_preparation:
                begin, stop = last_preparation
                self.blocked = max(0, min(start, stop) - max(self.submitted, begin))
        else:
            self.requeue += start - self.finished
            self.decode += end - start - batch_rebuild
            self.peer_rebuild += batch_rebuild
            if mixed:
                self.mixed_decode += end - start - batch_rebuild
                self.mixed_steps += 1
                if long_mixed:
                    self.long_mixed_steps += 1
                    self.long_mixed_decode += end - start - batch_rebuild
        self.finished = end
        self.steps += 1

    def payload(self, handoff_ms, sending):
        stages = dict(
            backlog=self.submitted - self.received,
            dispatch=self.started - self.submitted,
            requeue=self.requeue,
            peer_kv=self.peer_rebuild,
            kv=self.rebuild,
            handoff=handoff_ms / 1000,
            prefill=self.prefill - handoff_ms / 1000,
            decode=self.decode,
            publish=sending - self.finished,
            # Separate diagnostics, not additional stages on the critical path.
            background_kv=self.background,
            dispatch_in_kv=self.blocked,
            worker_cpu=self.worker_cpu,
            mixed_decode=self.mixed_decode,
            long_mixed_decode=self.long_mixed_decode,
        )
        return dict(
            received_s=self.received,
            sending_s=sending,
            rebuilt_tokens=self.rebuilt_tokens,
            continuations=self.steps - 1,
            mixed_steps=self.mixed_steps,
            long_mixed_steps=self.long_mixed_steps,
            **{f"{k}_ms": round(v * 1000, 4) for k, v in stages.items()},
        )
