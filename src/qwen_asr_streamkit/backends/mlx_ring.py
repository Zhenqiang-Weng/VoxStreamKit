"""M4 per-stream circular KV storage and causal attention over physical slots."""

import mlx.core as mx
from mlx_lm.models.cache import KVCache

# Split a short query across 32 SIMD groups. Each group visits every 32nd
# position, then an on-chip transpose assigns one output float4 per group.
_VECTOR = mx.fast.metal_kernel(
    name="streamkit_m4_ring_vector",
    input_names=["q", "keys", "values", "plan"],
    output_names=["out"],
    ensure_row_contiguous=False,
    source="""
    uint lane = thread_index_in_simdgroup;
    uint group = simdgroup_index_in_threadgroup;
    uint head = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint cap = keys_shape[2], n = q_shape[2];
    uint end = plan[1] - n + row + 1 - (row < plan[2] ? plan[3] : 0u);
    const device half4 *Q = reinterpret_cast<const device half4*>(
        q + head * q_strides[1] + row * 128);
    const device half4 *K = reinterpret_cast<const device half4*>(keys);
    const device half4 *V = reinterpret_cast<const device half4*>(values);
    float4 query = float4(Q[lane]) * 0.08838834764831845f;
    float4 acc = 0.0f;
    float peak = -1e30f, norm = 0.0f;
    for (uint i = group; i < end; i += 32) {
        uint physical = plan[0] + i;
        if (physical >= cap) physical -= cap;
        uint base = ((head/2)*cap + physical)*32 + lane;
        float score = simd_sum(dot(query, float4(K[base])));
        float next = max(peak, score);
        float a = metal::fast::exp(peak - next);
        float b = metal::fast::exp(score - next);
        acc = acc * a + float4(V[base]) * b;
        norm = norm * a + b;
        peak = next;
    }
    threadgroup float4 partial[32*33];
    threadgroup float2 stats[32];
    partial[33*group + lane] = acc;
    if (!lane) stats[group] = float2(peak, norm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 s = stats[lane];
    float weight = metal::fast::exp(s.x - simd_max(s.x));
    float inverse = 1.0f / simd_sum(s.y * weight);
    float4 total = simd_sum(partial[33*lane + group] * weight);
    if (!lane) {
        device half4 *Y = reinterpret_cast<device half4*>(out);
        Y[(head*n + row)*32 + group] = half4(total * inverse);
    }
    """,
)

# One SIMD group owns 8 queries and streams 16 keys at a time. QK and PV use
# 8x8 matrix instructions. The running max and denominator cover *both* sides
# of a wrap. Grouped queries share a KV head. No Tq x Tk mask is materialized.
_BLOCKS = mx.fast.metal_kernel(
    name="streamkit_m4_ring_attention",
    input_names=["q", "keys", "values", "plan"],
    output_names=["out"],
    header="#include <metal_simdgroup_matrix>\n",
    ensure_row_contiguous=False,
    source="""
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    uint col = ((lane >> 2) & 2) | (lane & 1);
    uint head = threadgroup_position_in_grid.x;
    uint tile = threadgroup_position_in_grid.y * 8;
    uint n = q_shape[2], cap = keys_shape[2];
    uint t = min(tile + row, n - 1);
    uint end = plan[1] - n + t + 1 - (t < plan[2] ? plan[3] : 0u);
    uint hi = min(tile + 8, n);
    uint stop = plan[1] - n + hi - (hi <= plan[2] ? plan[3] : 0u);
    const device half2 *Q = reinterpret_cast<const device half2*>(
        q + head * q_strides[1] + t * 128);
    const device half *K = keys + (head / 2) * cap * 128;
    const device half2 *V = reinterpret_cast<const device half2*>(
        values + (head / 2) * cap * 128);
    simdgroup_half8x8 query[16];
    simdgroup_float8x8 acc[16];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16; ++d) {
        half2 pair = Q[4*d + col];
        query[d].thread_elements()[0] = pair.x;
        query[d].thread_elements()[1] = pair.y;
        acc[d] = simdgroup_float8x8(0.0f);
    }
    float peak = -1e30f, denom = 0.0f;
    for (uint start = 0; start < stop; start += 16) {
        simdgroup_float8x8 dots[2];
        uint addr[2];
        float2 logits[2];
        float next = peak;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            // Origin and capacity are aligned to eight, including after a grow.
            addr[j] = (plan[0] + start + j*8) % cap;
            dots[j] = simdgroup_float8x8(0.0f);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16; ++d) {
                simdgroup_half8x8 key;
                simdgroup_load(key, K + addr[j]*128 + d*8, 128, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[j], query[d], key, dots[j]);
            }
            uint index = start + j*8 + col*2;
            float2 z = float2(dots[j].thread_elements()[0], dots[j].thread_elements()[1]);
            // log2(e) / sqrt(head dimension)
            z *= 0.1275174308246f;
            logits[j] = select(float2(-1e30f), z, uint2(index,index+1) < end);
            next = max(next, max(logits[j].x, logits[j].y));
        }
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 8));
        float rescale = metal::fast::exp2(peak - next);
        float sum = 0.0f;
        simdgroup_half8x8 weights[2];
        for (uint j = 0; j < 2; ++j) {
            float2 p = metal::fast::exp2(logits[j] - next);
            sum += p.x + p.y;
            weights[j].thread_elements()[0] = half(p.x);
            weights[j].thread_elements()[1] = half(p.y);
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        denom = denom * rescale + sum;
        peak = next;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; ++d) {
            acc[d].thread_elements()[0] *= rescale;
            acc[d].thread_elements()[1] *= rescale;
            for (uint j = 0; j < 2; ++j) {
                bool valid = start + j*8 + row < stop;
                half2 v = valid ? V[(addr[j]+row)*64 + d*4 + col] : half2(0);
                simdgroup_half8x8 value;
                value.thread_elements()[0] = v.x;
                value.thread_elements()[1] = v.y;
                simdgroup_multiply_accumulate(acc[d], weights[j], value, acc[d]);
            }
        }
    }
    if (tile + row >= n) return;
    device half2 *Y = reinterpret_cast<device half2*>(out) + (head*n + t)*64;
    for (uint d = 0; d < 16; ++d) {
        Y[d*4 + col] = half2(acc[d].thread_elements()[0] / denom,
                             acc[d].thread_elements()[1] / denom);
    }
    """,
)


def warmup():
    """Compile gap and wrap kernels before the first live preview needs them."""
    layer = RingKV(origin=416)
    plan = RingAttention([layer], 133, front=5, gap=3)
    rows = mx.zeros((1, 8, 133, 128), mx.float16)
    layer.append(rows, rows)
    q = mx.zeros((1, 16, 130, 128), mx.float16)
    mx.eval(plan(layer, q, 128**-0.5), plan(layer, q[:, :, -1:], 128**-0.5, suffix=True))


class _Storage:
    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = mx.zeros((1, 8, capacity, 128), mx.float16)
        self.values = mx.zeros((1, 8, capacity, 128), mx.float16)


class RingKV(KVCache):
    """One logical prefix. The active and next prefix may share disjoint slots."""

    capacity = 544
    reserve = 128

    def __init__(self, storage=None, origin=0, limit=None):
        self.storage = storage or _Storage(self.capacity)
        self.origin = origin
        self.limit = self.storage.capacity if limit is None else limit
        # Each simdgroup_load reads eight key rows without a per-row wrap.
        if origin % 8 or not 0 <= origin < self.storage.capacity:
            raise ValueError("Ring origin must be an aligned eight-row boundary")
        if not 0 < self.limit <= self.storage.capacity:
            raise ValueError("Invalid ring capacity limit")
        self.offset = 0

    def stage(self):
        split = self.storage.capacity - self.reserve
        if self.offset > split or self.storage.capacity > self.capacity:
            return RingKV()
        self.limit = split
        return RingKV(self.storage, (self.origin + split) % self.capacity, self.reserve)

    def read(self, array, start=0, stop=None):
        stop = self.offset if stop is None else stop
        if not 0 <= start <= stop <= self.offset:
            raise ValueError("Invalid logical KV slice")
        pos = (self.origin + start) % self.storage.capacity
        end = pos + stop - start
        first = array[..., pos : min(end, self.storage.capacity), :]
        if end <= self.storage.capacity:
            return first
        return mx.concatenate((first, array[..., : end - self.storage.capacity, :]), axis=2)

    @property
    def keys(self):
        return self.read(self.storage.keys)

    @property
    def values(self):
        return self.read(self.storage.values)

    def keys_and_values(self):
        return self.keys, self.values

    def ensure(self, end):
        if end <= self.limit:
            return
        # Detach before growing into another live prefix. Never evict unconsumed rows.
        size = max(self.capacity, (end + 127) // 128 * 128)
        new = _Storage(size)
        if self.offset:
            new.keys[..., : self.offset, :] = self.keys
            new.values[..., : self.offset, :] = self.values
        self.storage, self.origin, self.limit = new, 0, size

    def append(self, keys, values):
        end = self.offset + keys.shape[2]
        self.ensure(end)
        s = self.storage
        pos = (self.origin + self.offset) % s.capacity
        # MLX's Metal slice update can donate the old allocation. Keep writes
        # visible to its dependency tracker, including when a snapshot is live.
        stop = pos + keys.shape[2]
        if stop <= s.capacity:
            s.keys[..., pos:stop, :] = keys
            s.values[..., pos:stop, :] = values
        else:
            count = s.capacity - pos
            s.keys[..., pos:, :] = keys[..., :count, :]
            s.values[..., pos:, :] = values[..., :count, :]
            s.keys[..., : stop - s.capacity, :] = keys[..., count:, :]
            s.values[..., : stop - s.capacity, :] = values[..., count:, :]
        self.offset = end

    def update_and_fetch(self, keys, values):
        self.append(keys, values)
        return self.keys_and_values()


class RingCache(list):
    def stage_overlap(self):
        return RingCache(layer.stage() for layer in self)

    def rollover(self, staged):
        if staged is not None:
            for layer in staged:
                layer.limit = layer.storage.capacity
            return staged
        # Alignment replay can leave deeper layers shorter than shallow ones.
        # Start the next prompt at the same physical position at every layer.
        first = self[0]
        origin = (first.origin + ((first.offset + 7) // 8) * 8) % first.capacity
        for i, layer in enumerate(self):
            if layer.storage.capacity > layer.capacity:
                self[i] = RingKV(origin=origin)
                continue
            layer.origin = origin
            layer.offset = 0
            layer.limit = layer.capacity
        return self


class RingAttention:
    """A single causal plan reused by all layers of one request."""

    def __init__(self, cache, count, front=0, gap=0):
        first = cache[0]
        end = first.offset + count
        if end > first.limit:
            for layer in cache:
                layer.ensure(end)
        self.wrapped = first.origin + end > first.storage.capacity
        self.tiled = self.wrapped or bool(gap)
        self.plan = mx.array([first.origin, end, front, gap], mx.uint32) if self.tiled else None

    def __call__(self, cache, q, scale, suffix=False):
        if self.tiled and not (suffix and not self.wrapped):
            # The last layer may only evaluate prediction rows, which always
            # come after the inserted prefix.
            plan = self.plan
            if suffix:
                plan = mx.array([cache.origin, cache.offset, 0, 0], mx.uint32)
            if q.shape[2] <= 4:
                return _VECTOR(
                    inputs=[q, cache.storage.keys, cache.storage.values, plan],
                    grid=(1024 * 16, q.shape[2], 1),
                    threadgroup=(1024, 1, 1),
                    output_shapes=[q.shape],
                    output_dtypes=[mx.float16],
                )[0]
            return _BLOCKS(
                inputs=[q, cache.storage.keys, cache.storage.values, plan],
                grid=(32 * 16, (q.shape[2] + 7) // 8, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[q.shape],
                output_dtypes=[mx.float16],
            )[0]
        # MLX already has a tuned path for contiguous causal spans.
        return mx.fast.scaled_dot_product_attention(
            q, cache.keys, cache.values, scale=scale, mask="causal" if q.shape[2] > 1 else None
        )
