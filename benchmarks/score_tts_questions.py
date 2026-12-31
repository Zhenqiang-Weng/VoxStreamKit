"""Match original questions to independently scheduled phrases in a scored replay."""

import argparse
import csv
import json
from pathlib import Path

from benchmarks.compare import accuracy, normalize
from benchmarks.score_tts import save_rows, stats


def body_timings(run, speech):
    """Audit every phrase with the same anchor even when a separator moves."""
    # Only compare against actually confirmed prefixes, never count a
    # preview, a missing timestamp, or the start of an unrelated phrase.
    source = run["final"].encode("utf-16-le")
    for row in speech:
        start, end = int(row["source_start"]), int(row["source_end"])
        span = source[2 * start : 2 * end].decode("utf-16-le")
        while span and not span[-1].isalnum():
            span = span[:-1]
        body_end = start + len(span.encode("utf-16-le")) // 2
        wait = ""
        if span and int(row.get("started_playback") or 0):
            prefix = source[: 2 * body_end].decode("utf-16-le")
            at = next((r["at"] for r in run["rounds"] if r["stable"].startswith(prefix)), None)
            if at is not None:
                play = run["start"] + float(row["commit_ms"]) + float(row["play_ms"])
                wait = round(play - at, 2)
        yield dict(
            source_start=start,
            source_end=end,
            body_end=body_end,
            text=span,
            confirmed_to_play_ms=row.get("confirmed_to_play_ms", ""),
            body_to_play_ms=wait,
        )


def question_rows(manifest, run, speech):
    # No punctuation or abutting sentence boundaries are assumed. Avoid
    # assigning a neighbouring phrase's latency if transcript alignment fails.
    reference = "".join(item["text"] for item in manifest)
    if normalize(reference) != normalize(run["final"]):
        raise ValueError(
            "ASR text differs from the script. Review alignment before scoring questions."
        )
    spans = {}
    source = run["final"].encode("utf-16-le")
    for c, row in zip(run["commits"], speech, strict=True):
        bounds = (c["start"], c["end"])
        if bounds != (int(row["source_start"]), int(row["source_end"])):
            raise ValueError("speech.csv and run.json are not from the same replay")
        key = tuple(len(normalize(source[: 2 * i].decode("utf-16-le"))) for i in bounds)
        spans[key] = c, row

    end = 0
    for item in manifest:
        leader, question = item["text"].split("。")
        start = end + len(normalize(leader))
        end = start + len(normalize(question))
        commit, row = spans.get((start, end), ({}, {}))
        lag = row.get("confirmed_to_play_ms", "")
        if not commit:
            state = "not_separate"
        elif not int(row.get("started_playback") or 0):
            state = "not_started"
        elif lag == "":
            state = "no_round_timestamp"
        elif int(row["played_fully"]):
            state = "played"
        else:
            state = "interrupted"
        yield dict(
            id=item["id"],
            text=item["text"],
            question=question,
            language=commit.get("language", ""),
            translation=commit.get("text", ""),
            status=state,
            confirmed_to_play_ms=lag if state in ("played", "interrupted") else "",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        manifest = json.loads((folder.parent / "manifest.json").read_text())
        run = json.loads((folder / "run.json").read_text())
        print(folder, accuracy("".join(m["text"] for m in manifest), run["final"]))
        with (folder / "speech.csv").open(encoding="utf-8-sig") as f:
            speech = list(csv.DictReader(f))
        rows = list(question_rows(manifest, run, speech))
        save_rows(folder / "original_questions.csv", rows)
        waits = [float(r["confirmed_to_play_ms"]) for r in rows if r["confirmed_to_play_ms"] != ""]
        print("confirmed_to_play_ms", stats(waits), "within_2s", sum(t <= 2000 for t in waits))
        audit = list(body_timings(run, speech))
        save_rows(folder / "body_timings.csv", audit)
        body = [r["body_to_play_ms"] for r in audit if r["body_to_play_ms"] != ""]
        print("all_body_to_play_ms", stats(body), "within_2s", sum(t <= 2000 for t in body))


if __name__ == "__main__":
    main()
