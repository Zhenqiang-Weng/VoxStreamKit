"""Opt-in Metal path for the M4 and Qwen3-ASR-0.6B's INT8 decoder."""

from copy import copy

import mlx.core as mx
from mlx_lm.models.activations import swiglu

# One SIMD group owns one 128-element head. Adjacent lanes load four
# consecutive components each, so the non-interleaved RoPE partner is
# exactly 16 lanes away. Match MLX's half rounding *before* the norm weight.
_SOURCE = """
    uint h = thread_position_in_grid.x / 32;
    uint t = thread_position_in_grid.y;
    uint n = packed_shape[1];
    uint d = 4 * thread_index_in_simdgroup;
    uint m = slots_shape[0];
    int row = slots[2*t];
    float position = float(slots[2*t+1]);
    bool past = row < 0;
    if (past && h < 16) return;  // Reused tokens don't issue queries.
    uint src = past ? ((h%8)*(m-n) + uint(~row))*128 + d : (32*uint(row)+h)*128 + d;
    if (h >= 24) {
        uint dst = ((h - 24) * m + t) * 128 + d;
        for (uint i = 0; i < 4; ++i) values[dst+i] = past ? old_v[src+i] : packed[src+i];
        return;
    }

    half x[4];
    if (past) {
        // Already normalized and rotated. Apply just the change in audio length.
        for (uint i = 0; i < 4; ++i) x[i] = old_k[src+i];
    } else {
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            x[i] = packed[src+i];
            sum += float(x[i]) * float(x[i]);
        }
        float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
        for (uint i = 0; i < 4; ++i) {
            half w = h < 16 ? qw[d+i] : kw[d+i];
            x[i] = half(float(x[i]) * inv) * w;
        }
    }
    uint dst = (h < 16 ? h*n + uint(row) : (h-16)*m + t) * 128 + d;
    for (uint i = 0; i < 4; ++i) {
        float u = float(x[i]);
        float other = simd_shuffle_xor(u, 16);
        // log2(1_000_000) as float, with the same frequency ramp as fast.rope.
        float angle = position * metal::exp2(-float((d+i)%64) * (19.931568569324174f / 64));
        float c = metal::fast::cos(angle), s = metal::fast::sin(angle);
        half result = half(d < 64 ? u*c - other*s : other*s + u*c);
        if (h < 16) queries[dst+i] = result;
        else keys[dst+i] = result;
    }
"""


def check_device(args, bits):
    device = mx.device_info()["device_name"]
    if not (device == "Apple M4" or device.startswith("Apple M4 ")):
        raise ValueError(f"--m4-fusion requires Apple M4, found {device}")
    if (
        bits != 8
        or args.num_hidden_layers != 28
        or args.hidden_size != 1024
        or args.intermediate_size != 3072
        or (args.num_attention_heads, args.num_key_value_heads, args.head_dim) != (16, 8, 128)
        or args.rms_norm_eps != 1e-6
        or args.rope_theta != 1_000_000
        or (args.rope_scaling or {}).get("rope_type", "default") != "default"
    ):
        raise ValueError("--m4-fusion requires the Qwen3-ASR-0.6B-hf MLX INT8 layout")


def pack_projections(*layers, ready=None):
    """Join output rows without requantizing. Keep the standard API via shared views."""
    merged = copy(layers[0])
    if ready is not None:
        for field, value in ready.items():
            merged[field] = value
        return merged
    cuts = []
    start = 0
    for layer in layers[:-1]:
        start += layer.weight.shape[0]
        cuts.append(start)
    for field in ("weight", "scales", "biases"):
        merged[field] = mx.concatenate([layer[field] for layer in layers])
        for layer, piece in zip(layers, mx.split(merged[field], cuts), strict=True):
            layer[field] = piece
    return merged


class Layout:
    """One shared routing table per forward, built before any cache offsets change."""

    def __init__(self, requests, spans, after_audio):
        self.snapshots, self.kv_spans = [], []
        slots = []
        old = 0
        for req, span in zip(requests, spans, strict=True):
            first = len(slots)
            start = req.cache[0].offset
            begin = span.start
            past = req.preview
            if past is not None:
                front = len(req.head) + len(req.audio) + after_audio
                if not past.ids or begin + front >= span.stop:
                    raise ValueError("Preview requires a nonempty cached prefix and live suffix")
                slots.extend((begin + i, start + i) for i in range(front))
                delta = start + front - past.start
                # Bitwise complement distinguishes a snapshot row from a live one.
                slots.extend((~(old + i), delta) for i in range(len(past.ids)))
                self.snapshots.append(past)
                old += len(past.ids)
                start += front + len(past.ids)
                begin += front
            slots.extend((i, start + i - begin) for i in range(begin, span.stop))
            self.kv_spans.append(slice(first, len(slots)))
        self.slots = mx.array(slots, dtype=mx.int32)

    def history(self, index):
        pairs = [p.layers[index] for p in self.snapshots]
        for snapshot, (k, v) in zip(self.snapshots, pairs, strict=True):
            if k.shape != (1, 8, len(snapshot.ids), 128) or v.shape != k.shape:
                raise ValueError("Invalid M4 preview KV layout")
        if len(pairs) == 1:
            return pairs[0]
        return tuple(mx.concatenate(xs, axis=2) for xs in zip(*pairs, strict=True))


class M4Fusion:
    def __init__(self, lm, packed=None, *, tiles=False, compact=False):
        self.kernel = mx.fast.metal_kernel(
            name="streamkit_m4_qkv",
            input_names=["packed", "qw", "kw", "slots", "old_k", "old_v"],
            output_names=["queries", "keys", "values"],
            source=_SOURCE,
        )
        self.qkv, self.gate_up = [], []
        for index, block in enumerate(lm.layers):
            a, m = block.self_attn, block.mlp
            qkv = None if packed is None else packed[f"layers.{index}.self_attn.qkv"]
            gate = None if packed is None else packed[f"layers.{index}.mlp.gate_up"]
            self.qkv.append(pack_projections(a.q_proj, a.k_proj, a.v_proj, ready=qkv))
            self.gate_up.append(pack_projections(m.gate_proj, m.up_proj, ready=gate))
        mx.eval(self.qkv, self.gate_up, lm.parameters())
        self.output = [layer.self_attn.o_proj for layer in lm.layers]
        self.down = [layer.mlp.down_proj for layer in lm.layers]
        self.tiled_batches = 0
        self.vector_batches = 0
        self.compact = compact
        self.tiles = tiles
        if compact:
            from .mlx_tiles import CompactLinear, interleave

            # Release all row-major references, including the separate projections
            # used by branch scoring and audio-attention probes.
            for i, layer in enumerate(lm.layers):
                a, mlp = layer.self_attn, layer.mlp
                for ops in (self.qkv, self.output, self.gate_up, self.down):
                    ops[i] = CompactLinear(interleave(ops[i]))
                a.q_proj, a.k_proj, a.v_proj = self.qkv[i].split([2048, 3072])
                mlp.gate_proj, mlp.up_proj = self.gate_up[i].split([3072])
                a.o_proj, mlp.down_proj = self.output[i], self.down[i]
                mx.eval(
                    [ops[i].buffers for ops in (self.qkv, self.output, self.gate_up, self.down)]
                )
        elif tiles:
            from .mlx_tiles import TiledLinear

            for projections in (self.qkv, self.output, self.gate_up, self.down):
                projections[:] = [TiledLinear(p) for p in projections]
                mx.eval([p.buffers for p in projections])

    def project(self, index, attn, h, layout):
        n = h.shape[1]
        if self.compact and index == 0:
            if n <= 4:
                self.vector_batches += 1
            else:
                self.tiled_batches += 1
        elif self.tiles and index == 0 and self.qkv[0].supports(h):
            self.tiled_batches += 1
        m = len(layout.slots)
        qw, kw = attn.q_norm.weight, attn.k_norm.weight
        # No negative rows when m == n. Bind existing buffers to the unused inputs.
        old_k, old_v = layout.history(index) if m > n else (qw, kw)
        return self.kernel(
            inputs=[self.qkv[index](h), qw, kw, layout.slots, old_k, old_v],
            grid=(1024, m, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 16, n, 128), (1, 8, m, 128), (1, 8, m, 128)],
            output_dtypes=[mx.float16] * 3,
        )

    def mlp(self, index, h):
        gate, up = mx.split(self.gate_up[index](h), 2, axis=-1)
        return self.down[index](swiglu(gate, up))
