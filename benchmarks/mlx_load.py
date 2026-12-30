"""Time one fresh MLX startup through the server's first warmup. No transcripts saved."""

import argparse
import hashlib
import json
import threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from qwen_asr_streamkit import Stream, load_backend
from qwen_asr_streamkit.backends.mlx_pack import FILE
from qwen_asr_streamkit.server import DEFAULT_CONFIG

if __package__:
    from .realtime import audio
    from .strategy import MIB, process_memory
else:
    from realtime import audio
    from strategy import MIB, process_memory


def verify(model):
    from mlx.utils import tree_flatten

    from qwen_asr_streamkit.backends.mlx_m4 import M4Fusion

    weights = {}
    for name, tensors in (
        ("audio", model.encoder.w),
        ("lm", dict(tree_flatten(model.lm.parameters()))),
    ):
        digest = hashlib.sha256()
        for key, value in sorted(tensors.items()):
            digest.update(key.encode())
            digest.update(memoryview(np.asarray(value)).cast("B"))
        weights[name] = digest.hexdigest()
    pcm = audio("fleurs")[:434400]
    cfg = replace(DEFAULT_CONFIG, preview_cache=True)
    outputs = {}
    for name, path in (("normal", None), ("fusion", model.fusion or M4Fusion(model.lm))):
        model.fusion = path
        stream = Stream(model, cfg)
        events = stream.feed(pcm) + stream.finish()
        trace = [(e.end_ms, e.segment, e.final, e.token_ids, e.text, e.stable_text) for e in events]
        outputs[name] = dict(
            events=len(events), sha256=hashlib.sha256(json.dumps(trace).encode()).hexdigest()
        )
    return dict(weights=weights, streams=outputs)


def main(args):
    samples, done = [], threading.Event()

    def monitor():
        while not done.is_set():
            samples.append(process_memory()["footprint_mib"])
            done.wait(0.02)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    start = perf_counter()
    model = load_backend(args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_fusion=True)
    loaded = perf_counter()
    stream = Stream(model, replace(DEFAULT_CONFIG, preview_cache=True))
    stream.feed(np.zeros(3200, np.float32))
    stream.finish()
    end = perf_counter()
    done.set()
    thread.join()
    import mlx.core as mx

    stats = dict(
        backend=model.name,
        mlx=mx.__version__,
        device=mx.device_info()["device_name"],
        weight_bytes=(args.model / (FILE if model.prepacked else "model.safetensors"))
        .stat()
        .st_size,
        stages_s={k: round(v, 4) for k, v in model.load_times.items()},
        load_s=round(loaded - start, 4),
        warm_s=round(end - loaded, 4),
        ready_s=round(end - start, 4),
        peak_mlx_mib=round(mx.get_peak_memory() / MIB, 2),
        peak_footprint_mib=max(samples),
        ready_footprint_mib=process_memory()["footprint_mib"],
    )
    print(json.dumps(stats), flush=True)
    if args.verify:
        stats["verified"] = verify(model)
        print(stats["verified"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args())
