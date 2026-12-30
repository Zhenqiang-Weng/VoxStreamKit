"""Bounded posterior memory and a single competing suffix at an endpoint."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

Ids = tuple[int, ...]
LogProbs = tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class Candidate:
    token: int
    logp: float
    prior: float

    @property
    def score(self):
        return self.logp + self.prior


@dataclass(frozen=True)
class Revision:
    candidates: int
    changed: bool
    cached_rows: int
    compute_ms: float


class TailScorer:
    def __init__(
        self, eos, words: tuple[Ids, ...], bonus: float, history: float, top_k: int, tail: int
    ):
        self.eos = eos
        self.words = words
        self.bonus = bonus
        self.history = history
        self.top_k = top_k
        self.tail = tail
        self.reset()

    def reset(self):
        self.limit = 0
        self.ids: Ids = ()
        self.rows: dict[int, tuple[Candidate, ...]] = {}
        self.hits = 0

    def boost(self, parent: Ids, token: int, *, partial: bool) -> float:
        # Bonus only for a token that is already in the current model's top-k.
        # The final sequence score pays once per completed phrase.
        if token in self.eos:
            return 0.0
        best = 0.0
        for word in self.words:
            for n in range(min(len(word), len(parent) + 1), 0, -1):
                if token == word[n - 1] and (n == 1 or parent[1 - n :] == word[: n - 1]):
                    if n == len(word):
                        return self.bonus
                    if partial:
                        best = max(best, self.bonus * n / len(word))
                    break
        return best

    def rank(self, parent: Ids, fresh: LogProbs) -> tuple[Candidate, ...]:
        old = {}
        if len(parent) in self.rows and parent == self.ids[: len(parent)]:
            old = {c.token: math.exp(c.logp) for c in self.rows[len(parent)]}
            self.hits += 1
        choices = tuple(
            Candidate(t, lp, self.history * old.get(t, 0.0) if t not in self.eos else 0)
            for t, lp in fresh
        )
        # Honor acoustic stops. Don't extend silence to complete a hotword.
        if choices[0].token in self.eos:
            return choices
        return tuple(
            sorted(
                choices,
                key=lambda c: c.score + 0.5 * self.boost(parent, c.token, partial=True),
                reverse=True,
            )
        )

    def generate(self, prefix: Ids, first: LogProbs, limit: int, advance: Callable) -> Ids:
        self.hits = 0
        self.limit = len(prefix) + limit
        rows = {}
        ids = prefix
        fresh = first
        while True:
            row = self.rank(ids, fresh)
            rows[len(ids)] = row
            token = row[0].token
            if token in self.eos:
                break
            ids += (token,)
            if len(ids) - len(prefix) == limit:
                self.reset()
                return ids[len(prefix) :]
            fresh = advance(token)
        self.ids = ids
        self.rows = {n: r for n, r in rows.items() if n >= len(ids) - self.tail}
        return ids[len(prefix) :]

    def finalize(
        self, stable: Ids, ids: Ids, restart: Callable, advance: Callable
    ) -> tuple[Ids, Revision]:
        """Cache scores for the incumbent. Only a divergent branch needs fresh inference."""
        start = perf_counter()

        def result(best, count):
            return best, Revision(
                count, best != ids, len(self.rows), round((perf_counter() - start) * 1000, 2)
            )

        if ids != self.ids or len(ids) not in self.rows or ids[: len(stable)] != stable:
            return result(ids, 1)
        branch = None
        best_gap = -math.inf
        for pos, row in self.rows.items():
            if pos < len(stable) or pos >= len(ids):
                continue
            parent = ids[:pos]
            for alt in row[1:]:
                if alt.token in self.eos:
                    continue
                gap = alt.score - row[0].score + self.boost(parent, alt.token, partial=True)
                if gap >= -1.0 and gap > best_gap:
                    branch = (pos, alt)
                    best_gap = gap
        if branch is None:
            return result(ids, 1)

        pos, alt = branch

        def score(parent, c):
            return c.score + self.boost(parent, c.token, partial=False)

        incumbent = sum(score(ids[:i], self.rows[i][0]) for i in range(pos, len(ids) + 1))
        total = score(ids[:pos], alt)
        other = ids[:pos] + (alt.token,)
        # Never trust old downstream scores after a changed token. The EOS cost
        # is part of both path scores. Reject a branch that fails to terminate.
        fresh = restart(other)
        while len(other) <= len(ids) + 3:
            row = self.rank(other, fresh)
            chosen = row[0]
            total += score(other, chosen)
            if chosen.token in self.eos:
                return result(other if total > incumbent else ids, 2)
            if len(other) + 1 >= self.limit or len(other) == len(ids) + 3:
                break
            other += (chosen.token,)
            fresh = advance(chosen.token)
        return result(ids, 2)
