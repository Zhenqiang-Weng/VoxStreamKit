"""Measure M4 tiled and native quantized matmuls with the same real decoder weights."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from qwen_asr_streamkit import load_backend
from qwen_asr_streamkit.backends.mlx_tiles import CompactLinear

OUT = Path(__file__).parent / "results" / "m4-tiles" / "operators.json"
PROJECTIONS = ("qkv", "output", "gate_up", "down")


def profile(layers, rows, repeats, *, compact=False):
    candidates = [CompactLinear(op.buffers) for op in layers] if compact else layers
    xs = [mx.random.normal((1, rows, op.k), dtype=mx.float16) for op in layers]
    mx.eval(xs)
    # An independent FP32 reference for each projection in the first block.
    relative = {}
    for name, op, fn, x in zip(PROJECTIONS, layers[:4], candidates[:4], xs[:4], strict=True):
        q = op.original
        w = mx.dequantize(q.weight, q.scales, q.biases, group_size=64, bits=8)
        ref = x.astype(mx.float32) @ w.astype(mx.float32).T
        err = mx.linalg.norm(fn(x) - ref) / mx.linalg.norm(ref)
        relative[name] = err.item()
    if not all(v < 0.001 for v in relative.values()):
        raise ValueError(f"Projection drift at {rows} rows: {relative}")
    paths = ([op.original for op in layers], candidates)
    timings = [[], []]
    for i in range(repeats + 4):
        for path in (0, 1) if i % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            mx.eval([fn(x) for fn, x in zip(paths[path], xs, strict=True)])
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 4:
                timings[path].append(elapsed)
    base, candidate = (float(np.median(ts)) for ts in timings)
    return dict(
        rows=rows,
        native_ms=round(base, 3),
        tiled_ms=round(candidate, 3),
        saved_pct=round(100 * (1 - candidate / base), 2),
        relative_l2=relative,
    )


def main(args):
    mx.random.seed(42)
    model = load_backend(
        args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_int8_tiles=True
    )
    layers = [
        getattr(model.fusion, name)[i] for i in range(len(model.lm.layers)) for name in PROJECTIONS
    ]
    if not 1 <= args.layers <= len(model.lm.layers) or args.repeats < 1:
        raise ValueError("Invalid layer or repetition count")
    results = []
    sizes = (1, 2, 3, 4, 5, 8, 15) if args.compact else (16, 31, 64, 139, 225, 315, 360, 439)
    for rows in sizes:
        row = profile(
            layers[: args.layers * len(PROJECTIONS)], rows, args.repeats, compact=args.compact
        )
        results.append(row)
        print(row, flush=True)
    report = dict(
        device=mx.device_info()["device_name"],
        mlx=mx.__version__,
        repeats=args.repeats,
        layers=args.layers,
        projections=PROJECTIONS,
        compact=args.compact,
        packed_mib=sum(x.nbytes for op in layers for x in op.buffers) / 2**20,
        results=results,
    )
    if args.out is None:
        args.out = OUT.parent.with_name("m4-compact") / OUT.name if args.compact else OUT
    if not args.compact:
        report["total_extra_mib"] = report.pop("packed_mib")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=os.getenv("QWEN_ASR_STREAMKIT_MODEL", "models/Qwen3-ASR-0.6B-mlx-int8")
    )
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Compare native short projections to the shared layout",
    )
    parser.add_argument("--out", type=Path)
    main(parser.parse_args())
