"""Isolate a completed soak session and compare its token IDs without co-batching."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from qwen_asr_streamkit import Stream, load_backend
from qwen_asr_streamkit.server import DEFAULT_CONFIG

from .compare import distance, normalize
from .soak import RATE, corpus


def replay(model, pcm, config):
    stream = Stream(model, config)
    chunk = RATE * config.chunk_ms // 1000
    events = []
    for i in range(0, len(pcm), chunk):
        events.extend(stream.feed(pcm[i : i + chunk]))
        if config.fast_rollover and (i + chunk) % (chunk * config.window_chunks) == 0:
            stream.prepare_overlap()
    events.extend(stream.finish())
    text = normalize("".join(e.text for e in events if e.final))
    return text, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Fixed-clock run with plan.json and run.json")
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-mlx-int8"))
    parser.add_argument("--lane", type=int, default=2)
    parser.add_argument("--ordinal", type=int, default=0)
    args = parser.parse_args()
    plan = json.loads((args.folder / "plan.json").read_text())[args.lane]
    repeated = plan["repeated"]
    case = [*repeated, plan["bridge"], *repeated, plan["tail"]][args.ordinal]
    if case["mode"] != "finish":
        parser.error("Select a complete session")
    run = json.loads((args.folder / "run.json").read_text())
    policy = run["before"]["text_alignment"]
    config = replace(DEFAULT_CONFIG, preview_cache=True, text_alignment=policy)
    data = corpus()
    reference = normalize("".join(data[i][2] for i in case["ids"]))
    pcm = np.concatenate([data[i][1] for i in case["ids"]])
    model = load_backend(args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_compact=True)
    baseline, before = replay(model, pcm, config)
    fast, after = replay(model, pcm, replace(config, fast_rollover=True))
    result = dict(
        alignment=policy,
        lane=args.lane,
        ordinal=args.ordinal,
        duration_ms=len(pcm) * 1000 / RATE,
        chars=len(reference),
        baseline_errors=distance(baseline, reference),
        fast_errors=distance(fast, reference),
        paired_edits=distance(baseline, fast),
        baseline_cuts=[e.handoff.dropped_text_tokens for e in before if e.handoff],
        fast_cuts=[e.handoff.dropped_text_tokens for e in after if e.handoff],
        prepared=[e.handoff.prepared_audio for e in after if e.handoff],
        events=len(before),
        changed_tokens=[
            a.end_ms for a, b in zip(before, after, strict=True) if a.token_ids != b.token_ids
        ],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
