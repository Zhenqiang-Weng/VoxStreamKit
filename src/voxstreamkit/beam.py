"""Local, equal-length beam search before a streaming text commitment."""

from dataclasses import dataclass
from math import inf
from time import perf_counter

from .rescore import Ids, LogProbs


@dataclass(frozen=True)
class Review:
    tokens: Ids
    extra_rollback: int = 0
    searched: bool = False
    changed: bool = False
    search_ms: float = 0.0


def _search(backend, cache, offset, rows, tokens, width):
    """Expand at most three positions, then force up to two right-context tokens.

    All candidates explain exactly the same number of tokens. Pruning can drop
    the original greedy path, so retain its exact score as a fallback.
    """
    depth = min(3, len(tokens))
    eos = backend.prompt.eos
    # rows includes the terminal prediction, which need not have a KV entry.
    anchor = tuple(row[0][0] for row in rows[depth : depth + 2])
    live = [((), 0.0)]
    scores = [rows[0]]
    for i in range(depth):
        if i:
            scores = backend.branch_next(cache, offset, [path for path, _ in live], width)
        candidates = [
            (path + (token,), total + lp)
            for (path, total), row in zip(live, scores, strict=True)
            for token, lp in row
            if token not in eos
        ]
        live = sorted(candidates, key=lambda p: (-p[1], p[0]))[:width]
        if not live:
            break

    original = tokens[:depth]
    totals = {original: sum(row[0][1] for row in rows[: depth + len(anchor)])}
    others = {p: s for p, s in live if p != original}
    if others:
        right = backend.branch_score(cache, offset, list(others), anchor)
        for (path, total), lp in zip(others.items(), right, strict=True):
            totals[path] = total + lp
    ranked = sorted(totals, key=totals.get, reverse=True)
    best = ranked[0]
    margin = totals[best] - totals[ranked[1]] if len(ranked) > 1 else 0.0
    return best + tokens[depth:], margin


@dataclass(frozen=True)
class LocalReview:
    width: int
    rollback: int
    previews: tuple[Ids, ...]
    final: bool

    def apply(self, backend, cache, offset: int, tokens: Ids, rows: list[LogProbs]) -> Review:
        # Only positions about to become immutable are eligible. Once a token
        # ages out of the enlarged rollback window it must make progress.
        end = len(tokens) if self.final else len(tokens) - self.rollback
        start = max(0, end - (8 if self.final else min(self.rollback, 4)))
        for i in range(start, end):
            row = rows[i]
            gap = row[0][1] - row[1][1] if len(row) > 1 else inf
            revised = any(
                len(p) > i and p[:i] == tokens[:i] and p[i] != tokens[i] for p in self.previews
            )
            if not revised and gap >= 2.0:
                continue
            changed = False
            elapsed = 0.0
            if self.width > 1:
                begin = perf_counter()
                suffix, gap = _search(backend, cache, offset + i, rows[i:], tokens[i:], self.width)
                candidate = tokens[:i] + suffix
                # A fixed token count can still split a byte-level BPE character.
                if candidate != tokens and "\ufffd" not in backend.decode(candidate):
                    tokens = candidate
                    changed = True
                elapsed = round((perf_counter() - begin) * 1000, 3)
            hold = end - i if not self.final and (revised or gap < 1.0) else 0
            return Review(tokens, hold, self.width > 1, changed, elapsed)
        return Review(tokens)
