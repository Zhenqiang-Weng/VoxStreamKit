"""M4 W8A16 decoder projections. One 32-lane SIMD group owns a 16-by-16 tile."""

import mlx.core as mx

# Each SIMD lane reads two adjacent columns from each 8x8 B fragment.
# Both fragments fit in a single uchar4. Quantization parameters are shared
# across the eight K steps within one 64-channel affine group.
_SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    uint pair = ((lane >> 2) & 2) | (lane & 1);
    uint M = x_shape[1];
    uint tile = thread_position_in_grid.x / 32;
    uint m = thread_position_in_grid.y * 16 + row;
    uint col = tile * 8 + pair;
    const device half2 *X = reinterpret_cast<const device half2*>(x);
    const device uchar4 *W = reinterpret_cast<const device uchar4*>(w);
    const device half4 *S = reinterpret_cast<const device half4*>(scales);
    const device half4 *B = reinterpret_cast<const device half4*>(biases);
    device half2 *Y = reinterpret_cast<device half2*>(out);

    simdgroup_float8x8 acc[2][2];
    uint base[2];
    for (uint i = 0; i < 2; ++i) {
        // Invalid bottom rows still participate in the SIMD instructions.
        base[i] = min(m + i*8, M-1) * (K/2) + pair;
        for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    }
    for (uint g = 0; g < K/64; ++g) {
        uint block = tile*(K/64) + g;
        half4 scale = S[block*4 + pair];
        half4 bias = B[block*4 + pair];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8; ++k) {
            simdgroup_half8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) {
                half2 v = X[base[i] + g*32 + k*4];
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
            half4 v = fma(half4(W[(block*8 + k)*32 + lane]), scale, bias);
            b[0].thread_elements()[0] = v.x;
            b[0].thread_elements()[1] = v.y;
            b[1].thread_elements()[0] = v.z;
            b[1].thread_elements()[1] = v.w;
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < 2; ++i) {
        if (m + 8*i >= M) continue;
        for (uint j = 0; j < 2; ++j) {
            Y[(m + 8*i)*(N/2) + col + 4*j] = half2(
                acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
        }
    }
"""
_MATMUL = mx.fast.metal_kernel(
    name="streamkit_m4_int8_tile16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    header="#include <metal_simdgroup_matrix>\n",
    source=_SOURCE,
)


# The K coordinate of a lane is encoded in bits 1, 2 and 4. Reduce only
# across those lanes, keeping the two pairs of output columns independent.
_VECTOR = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tile = threadgroup_position_in_grid.x;
    uint row = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    uint pair = ((lane >> 2) & 2) | (lane & 1);
    const device uchar4 *W = reinterpret_cast<const device uchar4*>(w);
    const device half4 *S = reinterpret_cast<const device half4*>(scales);
    const device half4 *B = reinterpret_cast<const device half4*>(biases);
    device half2 *Y = reinterpret_cast<device half2*>(out);
    float4 acc[M];
    for (uint i = 0; i < M; ++i) acc[i] = 0.0f;
    for (uint g = sg; g < K/64; g += SG) {
        uint block = tile*(K/64) + g;
        half4 scale = S[block*4 + pair];
        half4 bias = B[block*4 + pair];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8; ++k) {
            half4 v = fma(half4(W[(block*8 + k)*32 + lane]), scale, bias);
            for (uint i = 0; i < M; ++i)
                acc[i] += float4(v) * float(x[i*K+g*64+k*8+row]);
        }
    }
    threadgroup float4 partial[SG*4*M];
    for (uint i = 0; i < M; ++i) {
        float4 r = acc[i];
        r += simd_shuffle_xor(r, 2);
        r += simd_shuffle_xor(r, 4);
        r += simd_shuffle_xor(r, 16);
        if (row == 0) partial[(sg*M+i)*4+pair] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j = thread_index_in_threadgroup;
    if (j < 4*M) {
        float4 r = 0.0f;
        for (uint s = 0; s < SG; ++s) r += partial[s*M*4+j];
        uint dst = (j/4)*(N/2) + tile*8 + j%4;
        Y[dst] = half2(r.xy);
        Y[dst+4] = half2(r.zw);
    }
"""
_MATVEC = mx.fast.metal_kernel(
    name="streamkit_m4_int8_matvec",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    source=_VECTOR,
)


def interleave(layer):
    """Permute bytes and metadata once. No requantization or full FP16 weight copy."""
    if layer.bits != 8 or layer.group_size != 64 or layer.mode != "affine" or "bias" in layer:
        raise ValueError("M4 tiles require bias-free affine INT8 projections, group size 64")
    n, groups = layer.scales.shape
    if (
        n % 16
        or layer.weight.shape != (n, groups * 16)
        or layer.weight.dtype != mx.uint32
        or layer.scales.dtype != mx.float16
        or layer.biases.shape != layer.scales.shape
        or layer.biases.dtype != mx.float16
    ):
        raise ValueError("Unexpected M4 INT8 weight layout")
    # Original N split into [tile, fragment, pair_hi, pair_lo, component].
    # Original K split into [group, step, row_hi, row_lo]. The physical lane
    # index is [row_hi, pair_hi, row_lo, pair_lo], followed by four bytes.
    w = layer.weight.view(mx.uint8).reshape(n // 16, 2, 2, 2, 2, groups, 8, 2, 4)
    w = mx.contiguous(w.transpose(0, 5, 6, 7, 2, 8, 3, 1, 4))
    w = w.reshape(n // 16, groups, 8, 128).view(mx.uint32)

    def params(tensor):
        tensor = tensor.reshape(n // 16, 2, 4, 2, groups).transpose(0, 4, 2, 1, 3)
        return mx.contiguous(tensor).reshape(n // 16, groups, 4, 4)

    return w, params(layer.scales), params(layer.biases)


class TiledLinear:
    def __init__(self, layer):
        self.original = layer
        self.buffers = interleave(layer)
        self.n, groups = layer.scales.shape
        self.k = groups * 64

    @staticmethod
    def supports(x):
        # Token-by-token continuations use MLX's native vector kernels.
        return x.ndim == 3 and x.shape[0] == 1 and x.shape[1] >= 16 and x.dtype == mx.float16

    def __call__(self, x):
        if not self.supports(x):
            return self.original(x)
        if x.shape[2] != self.k:
            raise ValueError("M4 INT8 input channels do not match the packed weight")
        return _matmul(x, self.buffers, self.k, self.n)


def _matmul(x, buffers, k, n):
    m = x.shape[1]
    return _MATMUL(
        inputs=[x, *buffers],
        grid=(n // 16 * 32, (m + 15) // 16, 1),
        threadgroup=(32, 1, 1),
        template=[("K", k), ("N", n)],
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.float16],
    )[0]


class CompactLinear:
    """One packed copy for prefill, continuations and auxiliary branch scoring."""

    def __init__(self, buffers):
        self.buffers = buffers
        tiles, groups = buffers[0].shape[:2]
        self.n, self.k = tiles * 16, groups * 64

    def split(self, cuts):
        # Q/K/V and gate/up boundaries align with complete output tiles.
        if any(c % 16 for c in cuts):
            raise ValueError("M4 weight views must split on 16-channel boundaries")
        parts = [mx.split(t, [c // 16 for c in cuts]) for t in self.buffers]
        return tuple(CompactLinear(view) for view in zip(*parts, strict=True))

    def __call__(self, x):
        if x.shape[-1] != self.k or x.dtype != mx.float16:
            raise ValueError("M4 compact projection expects matching FP16 input")
        shape = x.shape
        flat = x if x.ndim == 3 and shape[0] == 1 else x.reshape(1, -1, self.k)
        m = flat.shape[1]
        if m == 0:
            return mx.zeros((*shape[:-1], self.n), dtype=x.dtype)
        if m <= 4:
            groups = 4 if self.k == 1024 else 16
            y = _MATVEC(
                inputs=[flat, *self.buffers],
                grid=(32 * groups * (self.n // 16), 1, 1),
                threadgroup=(32 * groups, 1, 1),
                template=[("M", m), ("K", self.k), ("N", self.n), ("SG", groups)],
                output_shapes=[(1, m, self.n)],
                output_dtypes=[mx.float16],
            )[0]
        else:
            y = _matmul(flat, self.buffers, self.k, self.n)
        return y if flat is x else y.reshape(*shape[:-1], self.n)
