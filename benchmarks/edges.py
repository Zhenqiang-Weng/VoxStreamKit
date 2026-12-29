"""Compare character errors around the same reference positions, using edit alignment."""

import csv
from collections import Counter
from itertools import accumulate
from pathlib import Path

if __package__:
    from .compare import normalize
else:
    from compare import normalize

ROOT = Path(__file__).parent
RADIUS = 6


def align(ref, hyp):
    mapping, errors, _ = align_with_matches(ref, hyp)
    return mapping, errors


def align_with_matches(ref, hyp):
    """Backtrack a minimum edit path. Prefer diagonal alignments on ties."""
    rows = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        prev = rows[-1]
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a != b)))
        rows.append(row)
    i, j = len(ref), len(hyp)
    errors = []
    mapping = {}
    matches = {}
    while i or j:
        mapping[j] = i
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            if ref[i] != hyp[j]:
                errors.append((i, "S"))
            else:
                matches[i] = j
        elif j and rows[i][j] == rows[i][j - 1] + 1:
            j -= 1
            errors.append((i, "I"))
        else:
            i -= 1
            errors.append((i, "D"))
    mapping[0] = 0
    return mapping, errors, matches


def count_near(errors, covered):
    return Counter(op for i, op in errors if i in covered)


def main():
    output = ROOT / "results" / "windowed"
    results = []
    for name in ["fleurs", "narration"]:
        ref = normalize((ROOT / "data" / (name + ".txt")).read_text(encoding="utf-8"))

        def hypothesis(profile, name=name):
            return normalize((ROOT / "data" / f"{name}-{profile}.hyp").read_text(encoding="utf-8"))

        _, full = align(ref, hypothesis("exact"))
        for file in sorted(output.glob(name + "-*.cuts")):
            label = file.stem.split("-", 1)[1]
            hyp = hypothesis(label)
            cuts = list(accumulate(map(int, file.read_text().splitlines())))
            assert cuts[-1] == len(hyp)
            mapping, errors = align(ref, hyp)
            positions = [mapping[c] for c in cuts[:-1]]
            covered = {
                x for p in positions for x in range(max(0, p - RADIUS), min(len(ref), p + RADIUS))
            }
            local = count_near(errors, covered)
            base = count_near(full, covered)
            results.append(
                dict(
                    source=name,
                    profile=label,
                    transitions=len(positions),
                    nearby_chars=len(covered),
                    sub=local["S"],
                    delete=local["D"],
                    insert=local["I"],
                    total=local.total(),
                    full_context_total=base.total(),
                    all_errors=len(errors),
                )
            )
    with (output / "boundary-errors.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
