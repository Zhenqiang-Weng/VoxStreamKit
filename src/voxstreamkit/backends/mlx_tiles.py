"""M4 W8A16 decoder projections. One 32-lane SIMD group owns a 16-by-16 tile."""

from pathlib import Path

import mlx.core as mx

# Each SIMD lane reads two adjacent columns from each 8x8 B fragment.
# Both fragments fit in a single uchar4. Quantization parameters are shared
# across the eight K steps within one 64-channel affine group.
_SOURCE = (Path(__file__).with_name("metal") / "int8_tile.metal").read_text(encoding="utf-8")
_MATMUL = mx.fast.metal_kernel(
    name="streamkit_m4_int8_tile16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    header="#include <metal_simdgroup_matrix>\n",
    source=_SOURCE,
)


# The K coordinate of a lane is encoded in bits 1, 2 and 4. Reduce only
# across those lanes, keeping the two pairs of output columns independent.
_VECTOR = (Path(__file__).with_name("metal") / "int8_vector.metal").read_text(encoding="utf-8")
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
        template=[("K", k), ("N", n), ("TM", 2), ("TN", 1)],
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
