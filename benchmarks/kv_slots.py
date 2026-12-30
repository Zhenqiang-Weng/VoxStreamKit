"""M4 cache allocation probe, independent of the timed WebSocket benchmark."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def storage(array):
    """Return a transient pointer for comparison. Never hold a view across writes."""
    view = np.asarray(array)
    if view.flags.owndata or not view.flags.c_contiguous:
        raise ValueError("MLX did not provide a contiguous shared view")
    return view.ctypes.data


def _recording():
    from .soak import corpus

    data = corpus()
    audio = np.concatenate([data[i][1] for i in (36, 45, 9, 15, 35)])
    if len(audio) < 41 * 16000:
        raise ValueError("Expected at least 41 s of FLEURS audio")
    return audio[: 41 * 16000].reshape(-1, 3200)


def compare_slots(model_dir):
    """Isolate allocation from draft retries and early device dispatch."""
    from copy import copy
    from dataclasses import replace

    from qwen_asr_streamkit import Stream, load_backend
    from qwen_asr_streamkit.server import DEFAULT_CONFIG

    reference = load_backend(
        model_dir, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_compact=True
    )
    # Both streams share read-only weights. Only bind the two storage methods
    # to the experimental policy. No pointer probes in either timed path.
    allocation = copy(reference)
    allocation.m4_experimental = True
    recycled = copy(reference)
    recycled.new_cache = allocation.new_cache
    recycled.recycle_cache = allocation.recycle_cache
    config = replace(DEFAULT_CONFIG, preview_cache=True, fast_rollover=True)
    streams = [Stream(b, config) for b in (reference, recycled)]
    chunks = _recording()
    wall = np.zeros((len(chunks), 2))
    prep = np.zeros_like(wall)
    changed = []
    switches = 0
    for i, pcm in enumerate(chunks):
        outputs = []
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            stream = streams[j]
            start = perf_counter()
            events = stream.feed(pcm)
            wall[i, j] = (perf_counter() - start) * 1000
            if stream.sealed_overlap and (i + 1) % config.window_chunks == 0:
                start = perf_counter()
                stream.prepare_overlap()
                prep[i, j] = (perf_counter() - start) * 1000
            outputs.append([(e.end_ms, e.token_ids, e.final) for e in events])
        switches += len(outputs[0]) - 1
        if outputs[0] != outputs[1]:
            changed.append((i + 1) * config.chunk_ms)
    finals = [[e.token_ids for e in s.finish()] for s in streams]
    warmup = 6
    result = dict(
        rounds=len(chunks),
        switches=switches,
        warmup=warmup,
        changed_ms=changed,
        same_final=finals[0] == finals[1],
    )
    for j, mode in enumerate(("growing", "recycled")):
        times = wall[warmup:, j]
        result[mode] = dict(
            mean_ms=round(float(times.mean()), 3),
            p50_ms=round(float(np.median(times)), 3),
            p95_ms=round(float(np.percentile(times, 95)), 3),
            preparation_ms=np.round(prep[prep[:, j] > 0, j], 3).tolist(),
        )
    delta = wall[warmup:, 1] - wall[warmup:, 0]
    result["paired_median_delta_ms"] = round(float(np.median(delta)), 3)
    return result


def replay(model_dir, *, ring=False):
    """Check all 28 layers after real greedy forwards, without adding GPU fences."""
    from dataclasses import replace

    from qwen_asr_streamkit import Stream, load_backend
    from qwen_asr_streamkit.server import DEFAULT_CONFIG

    model = load_backend(
        model_dir,
        backend="mlx",
        mlx_bits=8,
        mlx_cache_mib=128,
        m4_experimental=not ring,
        m4_ring=ring,
    )
    stream = Stream(model, replace(DEFAULT_CONFIG, preview_cache=True, fast_rollover=True))
    slots, pointers, sizes = [], {}, set()
    origins = set()
    checks = changes = peak = 0
    forward = model.forward_batch

    def observe(requests, **kwargs):
        nonlocal checks, changes, peak
        result = forward(requests, **kwargs)
        cache = requests[0].cache
        slot = cache[0].storage if ring else cache
        if ring:
            origins.add(cache[0].origin)
        if not any(s is slot for s in slots):
            slots.append(slot)
        for layer in cache:
            peak = max(peak, layer.offset)
            buf = layer.storage if ring else layer
            sizes.add(buf.keys.shape[2])
            current = storage(buf.keys), storage(buf.values)
            if id(buf) in pointers:
                checks += 1
                changes += current != pointers[id(buf)]
            pointers[id(buf)] = current
        return result

    model.forward_batch = observe
    switches = proposals = matched = 0
    for pcm in _recording():
        events = stream.feed(pcm)
        event = events[-1]
        if event.end_ms % 4000 == 0:
            stream.prepare_overlap()
        switches += len(events) - 1
        proposals += event.stats.retry_tokens
        matched += event.stats.retry_accepted
    stream.finish()
    stats = dict(
        switches=switches,
        slots=len(slots),
        capacities=sorted(sizes),
        peak_offset=peak,
        layer_pair_checks=checks,
        pointer_pair_changes=changes,
        retry_tokens=proposals,
        retry_accepted=matched,
    )
    if ring:
        stats.update(origins=sorted(origins), wrapped=model.ring_wrapped, grows=model.ring_grows)
    return stats


def probe(factory, repetitions, *, recycle, fence):
    import mlx.core as mx

    # Two 4 s retained windows followed by 16 s of new audio. Confirmations
    # append a mutable text suffix and crop it before the next audio arrives.
    blocks = (60, 52, 52, 52, 52, 52)
    inputs = {
        n: (mx.full((1, 8, n, 128), 1, mx.float16), mx.full((1, 8, n, 128), 2, mx.float16))
        for n in (*blocks, 128)
    }
    mx.eval(list(inputs.values()))
    cache = factory()
    elapsed, capacities = [], set()
    changes = writes = 0
    previous = None
    for cycle in range(repetitions + 1):
        start = perf_counter()
        if not recycle:
            cache = factory()
        else:
            cache.trim(cache.offset)
        for n in blocks:
            for length in (n, 128):
                cache.update_and_fetch(*inputs[length])
                mx.eval(cache.keys, cache.values)
                if fence:
                    mx.synchronize()
                current = storage(cache.keys), storage(cache.values)
                if cycle:
                    changes += current != previous
                    writes += 1
                    capacities.add(cache.keys.shape[2])
                previous = current
                if length == 128:
                    cache.trim(length)
        if cycle:
            elapsed.append((perf_counter() - start) * 1000)
        if cache.offset != sum(blocks):
            raise AssertionError("Bad audio offset")
        keys, values = cache.keys_and_values()
        if not (np.all(np.asarray(keys) == 1) and np.all(np.asarray(values) == 2)):
            raise AssertionError("Invalid cache contents")
        del keys, values
    return dict(
        capacities=sorted(capacities),
        writes=writes,
        pointer_pair_changes=changes,
        p50_ms=round(float(np.median(elapsed)), 4),
        p95_ms=round(float(np.percentile(elapsed, 95)), 4),
    )


def main():
    from mlx_lm.models.cache import KVCache

    from qwen_asr_streamkit.backends.mlx_backend import _WindowKV

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--model", type=Path, help="Also replay a 41 s stream from the FLEURS corpus"
    )
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument(
        "--compare-only", action="store_true", help="Only time paired single-stream updates"
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.compare_only:
        if not args.model:
            parser.error("--compare-only requires --model")
        stats = compare_slots(args.model)
    else:
        stats = {
            mode: dict(
                growing=probe(KVCache, args.repetitions, recycle=False, fence=fence),
                recycled=probe(_WindowKV, args.repetitions, recycle=True, fence=fence),
            )
            for mode, fence in (("back_to_back", False), ("synchronized", True))
        }
        if args.model:
            stats["replay"] = replay(args.model)
    report = json.dumps(stats, indent=2)
    print(report)
    if args.out:
        args.out.write_text(report + "\n")


if __name__ == "__main__":
    main()
