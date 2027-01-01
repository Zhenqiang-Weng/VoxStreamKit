"""Time the shared Metal decoder projection kernels, without running a service."""

import argparse
import ast
import hashlib
import statistics
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx

from voxstreamkit import load_backend
from voxstreamkit.backends.mlx_tiles import _MATMUL, _SOURCE

from .m4_tiles import PROJECTIONS
from .soak import save


def tile_shape(rows):
    # Match M4::linear. All four ASR projections have a multiple of 32 columns.
    tm = 1 if 16 < rows <= 56 and (rows - 1) % 16 < 8 else 2
    return tm, 1 if rows <= 16 else 2


def project(x, op, tm, tn, *, original=None):
    m = x.shape[1]
    kernel = _MATMUL if original is None else original
    template = [("K", op.k), ("N", op.n)]
    if original is None:
        template.extend([("TM", tm), ("TN", tn)])
    elif (tm, tn) != (2, 1):
        raise ValueError("The archived kernel only supports 16x16 tiles")
    return kernel(
        inputs=[x, *op.buffers],
        grid=(op.n // (16 * tn) * 32, (m + 8 * tm - 1) // (8 * tm), 1),
        threadgroup=(32, 1, 1),
        template=template,
        output_shapes=[(m, op.n)],
        output_dtypes=[mx.float16],
    )[0]


def measure(ops, rows, repeats):
    tm, tn = tile_shape(rows)
    shapes = [(2, 1), (tm, tn)]
    x = [mx.random.normal((1, rows, op.k), dtype=mx.float16) for op in ops]
    mx.eval(x)

    def run(i):
        return [project(a, op, *shapes[i]) for a, op in zip(x, ops, strict=True)]

    before, after = run(0), run(1)
    equal = [mx.array_equal(a, b) for a, b in zip(before, after, strict=True)]
    mx.eval(equal)
    if not all(ok.item() for ok in equal):
        raise RuntimeError(f"Different FP16 projection outputs at {rows} rows")
    del before, after
    timings = [[], []]
    for j in range(-4, repeats):
        for i in (0, 1) if j % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            mx.eval(run(i))
            ms = (perf_counter_ns() - start) / 1e6
            if j >= 0:
                timings[i].append(ms)
    base, optimized = map(statistics.median, timings)
    return dict(
        rows=rows,
        tile=f"{tm * 8}x{tn * 16}",
        equal_projections=len(equal),
        baseline_ms=round(base, 4),
        candidate_ms=round(optimized, 4),
        saved_pct=round((1 - optimized / base) * 100, 2),
    )


def verify_original(path, ops):
    # Read the old literal without importing the archived Python module.
    literals = [
        ast.literal_eval(node.value)
        for node in ast.parse(path.read_bytes()).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "_SOURCE"
    ]
    if len(literals) != 1 or not isinstance(literals[0], str):
        raise ValueError("Expected a single original mlx_tiles.py kernel literal")
    source = literals[0]
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != "05696f6c9f370cef244c56939f2affb578e4202bf34bd63644dfc1e867d65e6e":
        raise ValueError("Unexpected archived kernel. Use mlx_tiles.py from 30598e04f1c2")
    original = mx.fast.metal_kernel(
        name="vox_int8_archived_16_test",
        input_names=["x", "w", "scales", "biases"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=source,
    )
    # Include both sides of each tile transition and the observed 84/115-row batches.
    small = (5, 8, 13, 15, 16, 17, 23, 24, 25, 31, 32)
    edges = (33, 35, 40, 41, 48, 49, 55, 56, 57)
    large = (64, 80, 84, 96, 112, 115, 128, 192, 432)
    results = []
    for m in small + edges + large:
        tm, tn = tile_shape(m)
        count = 0
        for start in range(0, len(ops), 8):
            checks = []
            for op in ops[start : start + 8]:
                x = mx.random.normal((1, m, op.k), dtype=mx.float16)
                a = project(x, op, 2, 1, original=original)
                b = project(x, op, tm, tn)
                checks.append(mx.array_equal(mx.view(a, mx.uint16), mx.view(b, mx.uint16)))
                count += a.size
            mx.eval(checks)
            for i, check in enumerate(checks, start):
                if not check.item():
                    raise RuntimeError(f"FP16 bit mismatch at {m} rows, projection {i}")
        results.append(
            dict(m=m, tile=f"{8 * tm}x{16 * tn}", comparisons=len(ops), fp16_elements=count)
        )
    return dict(
        reference_sha256=digest,
        active_sha256=hashlib.sha256(_SOURCE.encode()).hexdigest(),
        shapes=sorted({(op.k, op.n) for op in ops}),
        bit_equal_projections=sum(r["comparisons"] for r in results),
        bit_equal_fp16_elements=sum(r["fp16_elements"] for r in results),
        measurements=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B-mlx-int8")
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument(
        "--verify-original", type=Path, help="Check FP16 bits against archived mlx_tiles.py"
    )
    args = p.parse_args()
    seed = 120701 if args.verify_original else 42
    mx.random.seed(seed)
    model = load_backend(
        args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_int8_tiles=True
    )
    if not 1 <= args.layers <= len(model.lm.layers) or args.repeats < 2:
        raise ValueError("Invalid layer or repetition count")
    ops = [getattr(model.fusion, k)[i] for i in range(args.layers) for k in PROJECTIONS]
    if any(op.n % 32 for op in ops):
        raise ValueError("Expected 32-column aligned projection weights")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        device=mx.device_info()["device_name"],
        mlx=mx.__version__,
        layers=args.layers,
        projections=PROJECTIONS,
    )
    if args.verify_original:
        check = verify_original(args.verify_original, ops)
        save(args.out, dict(**metadata, seed=seed, weights=Path(args.model).name, **check))
        print("Bit-identical projections", check["bit_equal_projections"])
        return
    results = []
    for m in (5, 8, 16, 20, 24, 28, 32, 35, 40, 48, 56, 64, 80, 96, 112, 128, 192, 432):
        results.append(measure(ops, m, args.repeats))
        print(results[-1], flush=True)
    save(
        args.out,
        dict(
            **metadata,
            repeats=args.repeats,
            baseline_tile="16x16",
            metric="median host launch through mx.eval in ms",
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
