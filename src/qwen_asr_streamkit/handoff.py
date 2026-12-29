"""Map provisional audio-window boundaries onto the corrected text at rollover."""

from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .decoding import Ids


@dataclass(frozen=True)
class Handoff:
    retained_windows: int
    dropped_text_tokens: int
    window_mass: tuple[float, ...]
    reason: str
    compute_ms: float


def select_suffix(
    weights: np.ndarray, sizes: list[int], coverage: float
) -> tuple[int, tuple[float, ...], str]:
    """Select whole windows. Weights are causal P(audio key | text query) per head."""
    limit = len(sizes)
    if weights.ndim != 3 or not limit or min(sizes) < 1 or sum(sizes) > weights.shape[-1]:
        raise ValueError("Invalid attention or window dimensions")
    heads, queries, audio = weights.shape
    if queries < 6 or not heads or not np.isfinite(weights).all() or (weights < 0).any():
        return limit, (), "insufficient_evidence"
    # Select heads that move forward with the transcript. A constant attention
    # sink, a text-only head or a backwards pattern is poor acoustic evidence.
    mass = weights.sum(axis=-1)
    pos = (weights @ np.linspace(0, 1, audio, dtype=np.float32)) / np.maximum(mass, 1e-8)
    centered = pos - pos.mean(axis=1, keepdims=True)
    time = np.arange(queries) - (queries - 1) / 2
    norm = np.linalg.norm(centered, axis=1) * np.linalg.norm(time)
    corr = (centered @ time) / np.maximum(norm, 1e-8)
    quality = corr * np.sqrt(mass.mean(axis=1)) * np.ptp(pos, axis=1)
    valid = (mass.mean(axis=1) >= 0.05) & (corr >= 0.5) & (np.ptp(pos, axis=1) > 0.05)
    chosen = np.flatnonzero(valid)
    if not len(chosen):
        return limit, (), "no_tracking_heads"
    chosen = chosen[np.argsort(quality[chosen])[-4:]]
    # Use the last six text predictions, including the mutable suffix.
    recent = weights[chosen, -6:, :].mean(axis=(0, 1))
    if recent.sum() < 0.05:
        return limit, (), "low_audio_mass"
    recent = recent / recent.sum()
    offsets = np.cumsum([audio - sum(sizes), *sizes])
    blocks = tuple(float(recent[a:b].sum()) for a, b in zip(offsets[:-1], offsets[1:], strict=True))
    if sum(blocks) < 0.5:
        return limit, blocks, "outside_budget"
    # Keep a contiguous suffix covering the requested fraction of the mass
    # inside the overlap budget. Never splice disjoint fragments of speech.
    target = coverage * sum(blocks)
    for keep in range(1, limit):
        if sum(blocks[-keep:]) >= target:
            return keep, blocks, "coverage"
    return limit, blocks, "coverage"


def lexical_length(text: str) -> int:
    return sum(c.isalnum() for c in text)


class Boundaries:
    def __init__(self, keep_windows: int):
        # The oldest entry marks the end of the last window to evict.
        self.ends: deque[int] = deque(maxlen=keep_windows + 1)

    def record(self, hypothesis: str) -> None:
        self.ends.append(lexical_length(hypothesis))

    def trim(
        self, stable: Ids, decode: Callable[[Ids], str], hidden: int, keep: int | None = None
    ) -> int:
        if len(self.ends) != self.ends.maxlen:
            raise RuntimeError("Missing overlap boundary")
        if keep is not None:
            if not 0 < keep < len(self.ends):
                raise ValueError("Invalid overlap")
            while len(self.ends) > keep + 1:
                self.ends.popleft()
        target = self.ends.popleft()

        # Punctuation and tokenization can change between the checkpoint and
        # rollover. Use a lexical character count, never a fixed tokens/sec ratio.
        def count(n):
            return lexical_length(decode(stable[:n]))

        cut = bisect_right(range(len(stable) + 1), target, key=count) - 1
        while cut > hidden and decode(stable[:cut]).endswith("\ufffd"):
            cut -= 1
        cut = max(cut, hidden)
        # If a multi-character token straddles the estimated cut, choose the
        # closest complete boundary, preferring a little extra context on ties.
        following = cut + 1
        while following <= len(stable) and decode(stable[:following]).endswith("\ufffd"):
            following += 1
        if following <= len(stable) and abs(count(following) - target) < abs(count(cut) - target):
            cut = following
        removed = count(cut)
        self.ends = deque((max(0, x - removed) for x in self.ends), maxlen=self.ends.maxlen)
        return cut
