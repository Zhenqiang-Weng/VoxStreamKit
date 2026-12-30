"""Measure streaming strategies serially on Apple Silicon, without saving public text."""

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from qwen_asr_streamkit import Stream, StreamConfig, load_backend

if __package__:
    from .realtime import DATA, audio, play
else:
    from realtime import DATA, audio, play

OUT = DATA / "timing" / "strategy"
FUSION_OUT = DATA / "timing" / "fusion"
SOURCES = ("fleurs", "fleurs2", "lecture")
REVIEW_INPUTS = (*SOURCES, "fleurs3")
REVIEWS = ("beam2", "beam3", "beam4", "adaptive")
FUSIONS = ("fusion3", "fusion4", "fusion5")
FUSION_POLICIES = ("draft200", *FUSIONS)
WEIGHT_HASH = "d3f212dd20abecd315d830bc54ae3865e56ebfc3276484e57b771288ba27fd35"
MIB = 1024**2


def settings(policy):
    if policy in FUSIONS:
        return dict(settings("draft200"), fusion_rounds=int(policy[-1]))
    if policy in REVIEWS:
        width = 1 if policy == "adaptive" else int(policy[-1])
        return dict(settings("draft200"), beam_size=width, adaptive_rollback=True)
    if policy.startswith("official"):
        chunk = int(policy.removeprefix("official"))
        return dict(chunk_ms=chunk, unfixed=2, rollback_tokens=5, max_new_tokens=32)
    chunk = 200 if policy == "draft200" else int(policy.removeprefix("stream"))
    return asdict(
        StreamConfig(
            chunk_ms=chunk,
            window_chunks=4000 // chunk,
            segment_ms=24000,
            overlap_ms=8000,
            commit_ms=max(1000, chunk),
            rollback_tokens=4 if chunk == 200 else 5,
            max_new_tokens=48 if chunk == 200 else 32,
            draft_tokens=8 if policy == "draft200" else 0,
        )
    )


def new_stream(model, policy):
    config = settings(policy)
    if not policy.startswith("official"):
        return Stream(model, StreamConfig(**config))
    if __package__:
        from .official_mlx import CumulativeStream
    else:
        from official_mlx import CumulativeStream
    return CumulativeStream(model, **config)


def process_memory(pid=None):
    # macOS <sys/resource.h>, rusage_info_v0, including the 16-byte UUID.
    counters = (ctypes.c_uint64 * 12)()
    usage = ctypes.CDLL(None, use_errno=True).proc_pid_rusage
    usage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    if usage(os.getpid() if pid is None else pid, 0, ctypes.byref(counters)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return dict(rss_mib=round(counters[8] / MIB, 2), footprint_mib=round(counters[9] / MIB, 2))


def record(model, policy, source, out, meta, seconds=None, paced=True):
    import mlx.core as mx

    pcm = audio(source)
    if seconds:
        pcm = pcm[: int(seconds * 16000)]
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    initial = dict(mlx_mib=round(mx.get_active_memory() / MIB, 2), **process_memory())
    samples = []
    threshold = 30000
    last = perf_counter()

    def observe(event):
        nonlocal threshold, last
        samples.append(
            dict(
                mlx_peak_mib=round(mx.get_peak_memory() / MIB, 2),
                mlx_active_mib=round(mx.get_active_memory() / MIB, 2),
                mlx_cache_mib=round(mx.get_cache_memory() / MIB, 2),
                **process_memory(),
            )
        )
        mx.reset_peak_memory()
        if event.end_ms >= threshold:
            now = perf_counter()
            print(
                policy,
                source,
                round(event.end_ms / 1000, 1),
                "s",
                f"elapsed {now - last:.1f} s",
                f"step {event.stats.compute_ms:.1f} ms" if event.stats else "handoff",
                samples[-1],
                flush=True,
            )
            threshold += 30000
            last = now

    events = play(new_stream(model, policy), pcm, paced=paced, observe=observe)
    rows = []
    for (e, due, sent, ready), memory in zip(events, samples, strict=True):
        rows.append(
            dict(
                end_ms=e.end_ms,
                packet_ms=round(due * 1000, 4),
                sent_ms=round(sent * 1000, 4),
                ready_ms=round(ready * 1000, 4),
                segment=e.segment,
                text=e.text,
                stable=e.stable_text,
                final=e.final,
                stats=asdict(e.stats) if e.stats else None,
                memory=memory,
            )
        )
    log = dict(
        policy=policy,
        source=source,
        model=model.name,
        config=settings(policy),
        paced=paced,
        samples=len(pcm),
        pcm_sha256=hashlib.sha256(pcm).hexdigest(),
        initial=initial,
        meta=meta,
        rows=rows,
    )
    (out / f"{source}-{policy}.json").write_text(json.dumps(log, ensure_ascii=False))
    timed = [r for r in rows if r["stats"]]
    print(
        source,
        policy,
        len(timed),
        "updates",
        "p95 compute",
        round(np.percentile([r["stats"]["compute_ms"] for r in timed], 95), 2),
        "ms, peak",
        max(r["memory"]["mlx_peak_mib"] for r in timed),
        "MiB",
        flush=True,
    )


def main():
    import mlx.core as mx

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "policy",
        choices=[
            "official2000",
            "stream200",
            "stream2000",
            "official200",
            "draft200",
            "reviews",
            *REVIEWS,
            "fusions",
            *FUSIONS,
        ],
    )
    p.add_argument("--inputs", nargs="+", choices=REVIEW_INPUTS)
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-hf"))
    p.add_argument("--out", type=Path)
    p.add_argument("--seconds", type=float)
    p.add_argument("--unpaced", action="store_true")
    args = p.parse_args()
    is_fusion = args.policy == "fusions" or args.policy in FUSIONS
    args.out = args.out or (FUSION_OUT if is_fusion else OUT)
    if (args.seconds or args.unpaced) and args.out in (OUT, FUSION_OUT):
        p.error("Use a separate --out for partial or unpaced comparisons")
    if mx.default_device() != mx.gpu:
        raise RuntimeError("Expected Metal GPU")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.model / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != WEIGHT_HASH:
        raise ValueError("Unexpected checkpoint")
    start = perf_counter()
    model = load_backend(args.model, backend="mlx", language="zh", mlx_bits=8, mlx_cache_mib=128)
    meta = dict(
        device=mx.device_info()["device_name"],
        ram_mib=mx.device_info()["memory_size"] // MIB,
        os=platform.mac_ver()[0],
        python=platform.python_version(),
        model_sha256=digest,
        versions={p: version(p) for p in ("mlx", "mlx-lm", "numpy", "transformers")},
        load_s=round(perf_counter() - start, 3),
    )
    print(args.policy, meta, flush=True)
    groups = {"reviews": REVIEWS, "fusions": FUSION_POLICIES}
    policies = groups.get(args.policy, (args.policy,))
    inputs = args.inputs or (REVIEW_INPUTS if is_fusion or policies[0] in REVIEWS else SOURCES)
    for policy in policies:
        play(new_stream(model, policy), audio("narration")[:80000], paced=False)
    for i, source in enumerate(inputs):
        # New stream, new caches, identical weights. Balance order effects across sources.
        j = i % len(policies)
        for policy in policies[j:] + policies[:j]:
            record(model, policy, source, args.out, meta, args.seconds, not args.unpaced)


if __name__ == "__main__":
    main()
