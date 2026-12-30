"""Fuse sparse next-token posteriors from previous audio updates."""

from collections import deque
from dataclasses import dataclass
from math import exp, log
from time import perf_counter

from .rescore import Ids, LogProbs


@dataclass(frozen=True)
class FusionStats:
    rounds: int
    rows: int
    matched: int
    proposed: bool
    changed: bool
    compute_ms: float


@dataclass(frozen=True)
class FusionDecision:
    """Most recent substitution considered, in segment-relative token coordinates."""

    position: int
    original: int
    alternate: int
    log_gain: float
    right_delta: float | None


@dataclass(frozen=True)
class _Hypothesis:
    ids: Ids
    start: int
    rows: tuple[LogProbs, ...]

    def lookup(self, parent: Ids) -> LogProbs:
        pos = len(parent)
        if self.start <= pos < len(self.ids) and self.ids[:pos] == parent:
            return self.rows[pos - self.start]
        return ()


class PosteriorFusion:
    """One stream, one segment. The decision to commit is supplied by the caller."""

    def __init__(self, rounds: int, top_k: int):
        self.top_k = top_k
        self.history: deque[_Hypothesis] = deque(maxlen=rounds)
        self.last_decision: FusionDecision | None = None

    def reset(self):
        self.history.clear()
        self.last_decision = None

    def probabilities(self):
        if not self.history:
            return {}
        last = self.history[-1]
        return {
            last.start + i: tuple((token, exp(lp)) for token, lp in row)
            for i, row in enumerate(last.rows)
        }

    def update(self, backend, cache, offset, prefix, tokens, rows, commit_count):
        """Score only the caller's newly committable positions, never move its cut.

        'rows' are raw distributions under the current audio and the greedy path.
        Store those, never a fused score or a score conditioned on a different path.
        """
        start = perf_counter()
        self.last_decision = None
        raw = _Hypothesis(prefix + tokens, len(prefix), tuple(rows[: len(tokens)]))
        count = len(self.history)
        matched = 0
        proposal = None
        best_gain = 0.0
        for i in range(commit_count):
            parent = prefix + tokens[:i]
            previous = [row for h in self.history if (row := h.lookup(parent))]
            if len(previous) < 2:
                continue
            matched += 1
            # Two votes for the current distribution, one per compatible past
            # distribution. Missing top-k entries contribute zero probability.
            mass = {t: 2 * exp(lp) for t, lp in rows[i]}
            winners = set()
            for row in previous:
                winners.add(row[0][0])
                for t, lp in row:
                    if t in mass:
                        mass[t] += exp(lp)
            greedy = tokens[i]
            for t, lp in rows[i][1:]:
                if t not in winners or t in backend.prompt.eos or lp < rows[i][0][1] - 3.0:
                    continue
                gain = log(mass[t] / mass[greedy])
                if gain > best_gain:
                    proposal = (i, t)
                    best_gain = gain
        if proposal:
            i, token = proposal
            # Validate one alternate on the new audio. Reuse the prefix KV only
            # before the proposed substitution and force the same next 1-2 IDs.
            right = rows[i + 1 : i + 3]
            anchor = tuple(row[0][0] for row in right)
            original = sum(row[0][1] for row in right)
            candidate = tokens[:i] + (token,) + tokens[i + 1 :]
            right_delta = None
            if "\ufffd" not in backend.decode(candidate) and not backend.decode(
                candidate[:commit_count]
            ).endswith("\ufffd"):
                (alternate,) = backend.branch_score(cache, offset + i, [(token,)], anchor)
                right_delta = alternate - original
                if best_gain + alternate > original:
                    tokens = candidate
            self.last_decision = FusionDecision(
                len(prefix) + i, raw.ids[len(prefix) + i], token, best_gain, right_delta
            )
        self.history.append(raw)
        return tokens, FusionStats(
            count,
            len(raw.rows),
            matched,
            proposal is not None,
            tokens != raw.ids[raw.start :],
            round(1000 * (perf_counter() - start), 3),
        )
