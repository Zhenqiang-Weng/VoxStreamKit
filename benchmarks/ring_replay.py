"""Compare the M4 ring with compact greedy decoding on the same 205 blocks."""

import argparse
import json
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from qwen_asr_streamkit import Stream, load_backend
from qwen_asr_streamkit.server import DEFAULT_CONFIG

from .kv_slots import _recording, replay


def compare(model_dir):
    ring = load_backend(model_dir, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_ring=True)
    # Share read-only weights. The cache factory, attention dispatch and early
    # submission at layer six are selected by the per-backend ring switch.
    reference = copy(ring)
    reference.m4_ring = False
    reference.continuation_draft_limit = 0
    ring.warmup_attention()
    cfg = replace(DEFAULT_CONFIG, preview_cache=True, fast_rollover=True)
    streams = [Stream(b, cfg) for b in (reference, ring)]
    changed, handoffs, timings = [], [], []
    for i, pcm in enumerate(_recording()):
        outputs, times = [], [0, 0]
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            stream = streams[j]
            start = perf_counter()
            events = stream.feed(pcm)
            times[j] = (perf_counter() - start) * 1000
            if (i + 1) % cfg.window_chunks == 0:
                stream.prepare_overlap()
            outputs.append([(e.end_ms, e.final, e.token_ids, e.stable_text) for e in events])
        timings.append(times)
        if len(events) > 1:
            handoffs.append(events[-1].end_ms)
        if outputs[0] != outputs[1]:
            changed.append(events[-1].end_ms)
    finals = [[e.token_ids for e in s.finish()] for s in streams]
    report = dict(
        rounds=len(timings),
        handoffs_ms=handoffs,
        changed_ms=changed,
        same_final=finals[0] == finals[1],
        tiled=ring.ring_tiled,
        wrapped=ring.ring_wrapped,
        grows=ring.ring_grows,
        warmup=6,
    )
    latency = np.asarray(timings)[report["warmup"] :]
    for j, name in enumerate(("compact", "ring")):
        report[name] = {
            f"p{p}_ms": round(float(np.percentile(latency[:, j], p)), 3) for p in (50, 95, 99)
        }
    report["median_delta_ms"] = round(float(np.median(latency[:, 1] - latency[:, 0])), 3)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-mlx-int8"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--inspect-storage", action="store_true", help="Probe physical addresses outside timing"
    )
    args = parser.parse_args()
    stats = replay(args.model, ring=True) if args.inspect_storage else compare(args.model)
    result = json.dumps(stats, indent=2)
    print(result)
    if args.out:
        args.out.write_text(result + "\n")
