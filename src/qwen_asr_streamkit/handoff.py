"""Map provisional audio-window boundaries onto the corrected text at rollover."""

from bisect import bisect_right
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .decoding import Ids


@dataclass(frozen=True)
class TextAlignment:
    """Token offsets in the old prompt. No text or attention matrices are retained."""

    audio_cut: int
    lexical_cut: int
    cut: int
    reason: str
    cached: bool = False


@dataclass(frozen=True)
class Handoff:
    retained_windows: int
    dropped_text_tokens: int
    window_mass: tuple[float, ...]
    reason: str
    compute_ms: float
    alignment: TextAlignment | None = None
    prepared_audio: int = 0


def _tracking_heads(weights: np.ndarray) -> np.ndarray:
    heads, queries, audio = weights.shape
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
    return chosen[np.argsort(quality[chosen])[-4:]]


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
    chosen = _tracking_heads(weights)
    if not len(chosen):
        return limit, (), "no_tracking_heads"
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


def _monotone(values: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Weighted isotonic regression by pooling adjacent out-of-order predictions."""
    blocks = []
    for i, (value, weight) in enumerate(zip(values, mass, strict=True)):
        weight = max(float(weight), 1e-8)
        value = float(value)
        while blocks and blocks[-1][0] > value:
            prev, w, _ = blocks.pop()
            value = (prev * w + value * weight) / (w + weight)
            weight += w
        blocks.append((value, weight, i + 1))
    result = np.empty(len(values))
    start = 0
    for value, _, end in blocks:
        result[start:end] = value
        start = end
    return result


def align_text(
    weights: np.ndarray,
    *,
    audio_cut: int,
    query_end: int,
    lexical_cut: int,
    stable: Ids,
    hidden: int,
    decode: Callable[[Ids], str],
) -> TextAlignment:
    """Map a projected audio boundary to a safe split of the stable text.

    Row zero predicts token query_end - rows. Compute only the cumulative
    alignment at the one audio boundary that will actually be used.
    """

    def fallback(reason):
        return TextAlignment(audio_cut, lexical_cut, lexical_cut, reason)

    if (
        weights.ndim != 3
        or weights.shape[1] < 6
        or not 0 < audio_cut < weights.shape[-1]
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        return fallback("insufficient_evidence")
    start = query_end - weights.shape[1]
    if start < 0 or not start < lexical_cut < query_end:
        return fallback("outside_probe")
    heads = _tracking_heads(weights)
    if len(heads) < 2:
        return fallback("no_consensus")
    tracks = weights[heads]
    mass = tracks.sum(axis=-1)
    retained = tracks[:, :, audio_cut:].sum(axis=-1)
    # Fit each head separately. A few heads look ahead across long pauses.
    # The lower median requires a strict majority to reach the retained side.
    side = retained / np.maximum(mass, 1e-8)
    fits = [_monotone(row, w) for row, w in zip(side, mass, strict=True)]
    fitted = np.sort(fits, axis=0)[(len(heads) - 1) // 2]
    edge = int(np.searchsorted(fitted, 0.5))
    if not 0 < edge < len(fitted):
        return fallback("unbracketed")
    # A multi-character token can straddle the split. Preserve it only when
    # two heads see both sides locally, not just a distant following sentence.
    if fitted[edge - 1] >= 0.25:
        crossing = tracks[:, edge - 1]
        old = crossing[:, max(0, audio_cut - 6) : audio_cut].sum(axis=1)
        new = crossing[:, audio_cut : audio_cut + 6].sum(axis=1)
        if ((old >= 0.15) & (new >= 0.15)).sum() >= 2:
            edge -= 1
    if edge == 0:
        return fallback("unbracketed")
    # Two heads must independently see old speech and retained speech nearby.
    local = slice(max(0, edge - 3), min(len(fitted), edge + 4))
    left = slice(local.start, edge)
    right = slice(edge, local.stop)
    before = ((side[:, left] <= 0.25) & (mass[:, left] >= 0.05)).any(axis=1)
    after = ((side[:, right] >= 0.75) & (mass[:, right] >= 0.05)).any(axis=1)
    if (before & after).sum() < 2 or (mass[:, edge - 1 : edge + 1].mean(axis=0) < 0.05).any():
        return fallback("weak_boundary")
    # A disagreement across a pause is not evidence for a straddling word.
    # At 13 audio tokens/second, require a full second of separation per side.
    peaks = tracks[:, edge].argmax(axis=1) - audio_cut
    strong = mass[:, edge] >= 0.05
    if (strong & (peaks < -13) & (side[:, edge] < 0.25)).any() and (
        strong & (peaks > 13) & (side[:, edge] > 0.75)
    ).any():
        return fallback("ambiguous_pause")
    cut = start + edge
    if not hidden <= cut <= len(stable):
        return fallback("outside_stable")
    # A Unicode character may span multiple token IDs. Keep all of its bytes.
    while cut > hidden and decode(stable[:cut]).endswith("\ufffd"):
        cut -= 1
    # Punctuation often attends to the upcoming speech after a pause.
    while cut < len(stable):
        token = decode(stable[cut : cut + 1])
        if not token or not all(c in "。！？.!?，,、；;" for c in token):
            break
        cut += 1
    if abs(cut - lexical_cut) > 3:
        return fallback("large_shift")
    return TextAlignment(audio_cut, lexical_cut, cut, "attention")


class Boundaries:
    def __init__(self, keep_windows: int):
        # The oldest entry marks the end of the last window to evict.
        self.ends: deque[int] = deque(maxlen=keep_windows + 1)

    def record(self, hypothesis: str) -> None:
        self.ends.append(lexical_length(hypothesis))

    def estimate(
        self, stable: Ids, decode: Callable[[Ids], str], hidden: int, keep: int | None = None
    ) -> int:
        if len(self.ends) != self.ends.maxlen:
            raise RuntimeError("Missing overlap boundary")
        keep = len(self.ends) - 1 if keep is None else keep
        if not 0 < keep < len(self.ends):
            raise ValueError("Invalid overlap")
        target = self.ends[-keep - 1]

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
        return cut

    def trim(
        self,
        stable: Ids,
        decode: Callable[[Ids], str],
        hidden: int,
        keep: int | None = None,
        *,
        alignment: TextAlignment | None = None,
    ) -> int:
        cut = alignment.cut if alignment else self.estimate(stable, decode, hidden, keep)
        keep = len(self.ends) - 1 if keep is None else keep
        # Rebase the still-live checkpoints by the actual cut, not the original guess.
        removed = lexical_length(decode(stable[:cut]))
        remaining = list(self.ends)[-keep:]
        self.ends = deque((max(0, x - removed) for x in remaining), maxlen=self.ends.maxlen)
        return cut
