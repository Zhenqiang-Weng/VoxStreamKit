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

    def step(self, start, end, batch_rebuild, last_preparation):
        # Each stream experiences the wall time of the shared batch. Do not
        # divide by batch size or add overlapping GPU and CPU timers.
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
        )
        return dict(
            received_s=self.received,
            sending_s=sending,
            rebuilt_tokens=self.rebuilt_tokens,
            continuations=self.steps - 1,
            **{f"{k}_ms": round(v * 1000, 4) for k, v in stages.items()},
        )
