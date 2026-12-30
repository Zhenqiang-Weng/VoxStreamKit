"""M4 experiment: one compiled token, 512 cached positions, a dynamic write offset."""

import argparse
import json
from pathlib import Path
from time import perf_counter, thread_time
from types import SimpleNamespace

import numpy as np

from qwen_asr_streamkit import load_backend

from .kv_slots import storage


def compile_one(model, capacity):
    """A single greedy continuation, with position and mask supplied as array data."""
    import mlx.core as mx

    lm, fusion = model.lm, model.fusion

    @mx.compile
    def step(ids, slots, state):
        x = lm.embed_tokens(ids)
        layout = SimpleNamespace(slots=slots)
        offset = slots[0, 1:2]
        mask = (mx.arange(capacity) <= offset).reshape(1, 1, 1, capacity)
        after = []
        for i, layer in enumerate(lm.layers):
            attn = layer.self_attn
            q, k, v = fusion.project(i, attn, layer.input_layernorm(x), layout)
            old_k, old_v = state[i]
            k = mx.slice_update(old_k, k, offset, axes=(2,))
            v = mx.slice_update(old_v, v, offset, axes=(2,))
            after.append((k, v))
            h = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
            x = x + fusion.output[i](h.transpose(0, 2, 1, 3).reshape(1, 1, -1))
            x = x + fusion.mlp(i, layer.post_attention_layernorm(x))
        scores = lm.embed_tokens.as_linear(lm.norm(x[0]))
        return mx.argmax(scores, axis=-1), after

    def call(cache, token):
        pos = cache[0].offset
        if pos >= capacity:
            raise ValueError("Fixed graph cannot append beyond its allocated length")
        ids = mx.array([[token]], mx.int32)
        slots = mx.array([[0, pos]], mx.int32)
        answer, after = step(ids, slots, [(c.keys, c.values) for c in cache])
        for c, (k, v) in zip(cache, after, strict=True):
            c.keys, c.values, c.offset = k, v, pos + 1
        return answer.item()

    return call


def compare(model, steps=300, warmup=6):
    def eager(cache, token):
        return model.forward(cache, (), None, (token,))

    # Feed the same tokens even on a disagreement, so later prompts stay paired.
    words = model.encode_text("我们现在在这里进行关于连续语音的测试。")
    caches = [model.new_cache(), model.new_cache()]
    for cache in caches:
        model.forward(cache, (), None, (words * 40)[:135])
    capacity = caches[1][0].keys.shape[2]
    methods = [eager, compile_one(model, capacity)]
    timings = [[], []]
    previous, changed = [None, None], [0, 0]
    mismatches = []
    for i in range(steps):
        token = words[i % len(words)]
        answers = []
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            cache = caches[j]
            start, cpu = perf_counter(), thread_time()
            answer = methods[j](cache, token)
            timings[j].append(((perf_counter() - start) * 1000, (thread_time() - cpu) * 1000))
            answers.append(answer)
            pointers = tuple((storage(p.keys), storage(p.values)) for p in cache)
            if i and pointers != previous[j]:
                changed[j] += 1
            previous[j] = pointers
        if answers[0] != answers[1]:
            mismatches.append(i)
    result = dict(capacity=capacity, steps=steps, warmup=warmup, changed_predictions=mismatches)
    for j, name in enumerate(("eager", "compiled")):
        measures = dict(first_ms=round(timings[j][0][0], 3), storage_changes=changed[j])
        for column, key in enumerate(("wall_ms", "worker_cpu_ms")):
            sample = np.asarray(timings[j][warmup:])[:, column]
            measures[key] = {
                f"p{q}": round(float(np.percentile(sample, q)), 3) for q in (50, 95, 99)
            }
        result[name] = measures
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-ASR-0.6B-mlx-int8"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    backend = load_backend(
        args.model, backend="mlx", mlx_bits=8, mlx_cache_mib=128, m4_experimental=True
    )
    report = json.dumps(compare(backend), indent=2)
    print(report)
    if args.out:
        args.out.write_text(report + "\n")
