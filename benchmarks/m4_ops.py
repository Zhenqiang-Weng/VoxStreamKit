"""Isolate M4 decoder projection costs on actual layers with fixed synthetic inputs."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from qwen_asr_streamkit import load_backend
from qwen_asr_streamkit.backends.mlx_m4 import Layout

OUT = Path(__file__).parent / "results" / "m4-fusion" / "operators.json"


def profile(model, tokens, repeats):
    # One contiguous span, no shared text, no sampling. Materialize every result.
    start = 127
    req = SimpleNamespace(cache=[SimpleNamespace(offset=start)], preview=None)
    layout = Layout([req], [slice(0, tokens)], 0)
    x = mx.random.normal((1, tokens, 1024), dtype=mx.float16)
    mx.eval(x, layout.slots)

    def reference(i, block):
        a = block.self_attn
        q = a.q_norm(a.q_proj(x).reshape(1, tokens, 16, 128)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(1, tokens, 8, 128)).transpose(0, 2, 1, 3)
        v = a.v_proj(x).reshape(1, tokens, 8, 128).transpose(0, 2, 1, 3)
        return a.rope(q, offset=start), a.rope(k, offset=start), v, block.mlp(x)

    def fused(i, block):
        f = model.fusion
        return *f.project(i, block.self_attn, x, layout), f.mlp(i, x)

    def run(fn):
        outputs = [fn(i, b) for i, b in enumerate(model.lm.layers)]
        mx.eval(outputs)
        return outputs

    # Check the projection and the MLP separately, across all 28 layers.
    ref, other = run(reference), run(fused)
    errors = [
        mx.max(mx.abs(a - b))
        for original, merged in zip(ref, other, strict=True)
        for a, b in zip(original, merged, strict=True)
    ]
    maxima = np.array(mx.stack(errors)).reshape(-1, 4).max(0).tolist()
    del ref, other, errors
    timings = {"reference": [], "fused": []}
    for i in range(repeats + 4):
        for fn in (reference, fused) if i % 2 == 0 else (fused, reference):
            start_ns = perf_counter_ns()
            run(fn)
            ms = (perf_counter_ns() - start_ns) / 1e6
            if i >= 4:
                timings[fn.__name__].append(ms)
    base, opt = (float(np.median(v)) for v in timings.values())
    return dict(
        tokens=tokens,
        max_abs_q_k_v_mlp=maxima,
        reference_ms=round(base, 3),
        fused_ms=round(opt, 3),
        saved_pct=round(100 * (1 - opt / base), 2),
    )


def main(args):
    mx.random.seed(42)
    model = load_backend(args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_fusion=True)
    rows = []
    for n in (1, 4, 24, 128):
        row = profile(model, n, args.repeats)
        print(row, flush=True)
        rows.append(row)
    stats = dict(
        device=mx.device_info()["device_name"],
        mlx=mx.__version__,
        repeats=args.repeats,
        layers=len(model.lm.layers),
        rows=rows,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=os.getenv("QWEN_ASR_STREAMKIT_MODEL", "models/Qwen3-ASR-0.6B-hf")
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--repeats", type=int, default=30)
    main(parser.parse_args())
