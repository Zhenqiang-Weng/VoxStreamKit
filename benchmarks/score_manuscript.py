"""Score the fixed Bilibili speech against a manuscript, not verbatim ground truth."""

import csv
import json
import re
import unicodedata
from pathlib import Path

if __package__:
    from .compare import accuracy, normalize
    from .edges import align
else:
    from compare import accuracy, normalize
    from edges import align

ROOT = Path(__file__).parent
DIGITS = "零一二三四五六七八九"


def _spoken(match):
    # Only the simple cardinal numbers and percentages present in this speech.
    n = int(match[1])
    hundreds, m = divmod(n, 100)
    tens, units = divmod(m, 10)
    word = DIGITS[hundreds] + "百" if hundreds else ""
    if tens:
        word += ("" if 10 <= n < 20 else DIGITS[tens]) + "十"
    elif hundreds and units:
        word += "零"
    if units or not n:
        word += DIGITS[units]
    return ("百分之" if match[2] else "") + word


def spoken(text):
    return re.sub(
        r"(?<!\d)([1-9]\d{0,2}|0)(%?)(?!\d)", _spoken, unicodedata.normalize("NFKC", text)
    )


def main():
    results = ROOT / "results" / "bilibili"
    ref = (ROOT / "data" / "speech.txt").read_text(encoding="utf-8")
    ref_spoken = normalize(spoken(ref))
    rows = []
    for f in sorted(results.rglob("speech-*.json")):
        metrics = json.loads(f.read_text(encoding="utf-8"))
        hyp = (ROOT / "data" / (f.stem + ".hyp")).read_text(encoding="utf-8")
        if accuracy(ref, hyp) != metrics["cer"]:
            raise ValueError(f"Stale hypotheses for {f.stem}")
        _, errors = align(ref_spoken, normalize(spoken(hyp)))
        rows.append(
            dict(
                run=f.relative_to(results).with_suffix("").as_posix(),
                manuscript_chars=metrics["cer"]["chars"],
                edits=metrics["cer"]["errors"],
                diff_pct=metrics["cer"]["cer"],
                spoken_chars=len(ref_spoken),
                spoken_edits=len(errors),
                spoken_diff_pct=round(100 * len(errors) / len(ref_spoken), 3),
                substitutions=sum(op == "S" for _, op in errors),
                insertions=sum(op == "I" for _, op in errors),
                deletions=sum(op == "D" for _, op in errors),
            )
        )
    if not rows:
        raise ValueError("Run the speech benchmark first")
    with (results / "manuscript.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
