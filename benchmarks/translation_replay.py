"""Compare local translation decoders on identical requests without recording text in results."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from voxstreamkit.translation import _source, _translate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--requests", type=Path, required=True, help="JSONL translation requests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    requests = [json.loads(line) for line in args.requests.read_text().splitlines() if line.strip()]
    if not requests:
        parser.error("Provide at least one request")
    import mlx.core as mx

    def decode(mode, request):
        t0 = perf_counter()
        reply = _translate(
            args.model,
            _source(args.language),
            request["target_language"],
            request["text"],
            0,
            mode != "reference",
            request.get("draft", "") if mode == "verify" else "",
        )
        mx.synchronize()
        return reply, round((perf_counter() - t0) * 1000, 2)

    modes = ["reference", "fused", "verify"]
    for mode in modes:
        decode(mode, next((r for r in requests if r.get("draft")), requests[0]))
    rows = []
    for index, request in enumerate(requests):
        row = {
            "request": index + 1,
            "target": request["target_language"],
            "source_chars": len(request["text"]),
            "draft_chars": len(request.get("draft", "")),
        }
        # Rotate first position across runs. With no draft, both fast paths are identical.
        order = modes if request.get("draft") else modes[:2]
        first = index % len(order)
        replies = {}
        for mode in order[first:] + order[:first]:
            replies[mode], row[mode + "_ms"] = decode(mode, request)
        if "verify" not in replies:
            replies["verify"] = replies["fused"]
            row["verify_ms"] = row["fused_ms"]
        for mode in modes[1:]:
            row[mode + "_exact"] = int(replies[mode] == replies["reference"])
        rows.append(row)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for label, subset in [("all", rows), ("drafts", [r for r in rows if r["draft_chars"]])]:
        if not subset:
            continue
        for mode in modes:
            ms = [r[mode + "_ms"] for r in subset]
            exact = sum(r.get(mode + "_exact", 1) for r in subset)
            print(
                label,
                mode,
                len(ms),
                f"mean={np.mean(ms):.2f} p95={np.percentile(ms, 95):.2f}",
                f"exact={exact}",
            )


if __name__ == "__main__":
    main()
