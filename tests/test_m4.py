"""The M4 option should never require MLX on other platforms."""

import os

import pytest

from voxstreamkit import load_backend
from voxstreamkit.cli import parser


def test_cli_keeps_m4_opt_in():
    assert not parser().parse_args(["in.wav"]).m4_fusion
    assert not parser().parse_args(["in.wav"]).m4_int8_tiles
    assert not parser().parse_args(["in.wav"]).m4_ring
    assert parser().parse_args(["in.wav", "--m4-ring"]).m4_ring
    assert parser().parse_args(["in.wav", "--m4-int8-tiles"]).m4_int8_tiles
    opts = parser().parse_args(["in.wav", "--m4-compact", "--sentence-guard", "--zh-numbers"])
    assert opts.m4_compact and opts.sentence_guard and opts.zh_numbers
    opts = parser().parse_args(["in.wav", "--backend", "mlx", "--mlx-bits", "8", "--m4-fusion"])
    assert opts.m4_fusion and opts.mlx_bits == 8


@pytest.mark.skipif(
    "mlx-compact" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 Metal runtime",
)
def test_window_storage_recycles_lengths_but_never_truncates_a_long_prompt():
    from types import SimpleNamespace

    import mlx.core as mx

    from voxstreamkit.backends.mlx_backend import MLXBackend

    model = MLXBackend.__new__(MLXBackend)
    model.compact = True
    model.m4_experimental = True
    model.lm = SimpleNamespace(layers=[None])
    cache = model.new_cache()
    layer = cache[0]
    prefix = mx.ones((1, 8, 512, 128), mx.float16)
    layer.update_and_fetch(prefix, prefix)
    assert layer.keys.shape[2] == 512
    assert model.recycle_cache(cache) is cache and layer.offset == 0
    fresh = mx.zeros((1, 8, 2, 128), mx.float16)
    k, v = layer.update_and_fetch(fresh, fresh)
    assert mx.array_equal(k, fresh).item() and mx.array_equal(v, fresh).item()
    k, v = layer.update_and_fetch(prefix, prefix)
    assert layer.offset == k.shape[2] == v.shape[2] == 514
    assert mx.array_equal(k[..., 2:, :], prefix).item()
    assert model.recycle_cache(cache) is None


@pytest.mark.parametrize(("backend", "bits"), [("torch", 8), ("mlx", 4), ("mlx", None)])
def test_m4_rejects_wrong_runtime_or_quantization_before_importing_mlx(tmp_path, backend, bits):
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="m4-fusion"):
        load_backend(tmp_path, backend=backend, mlx_bits=bits, m4_fusion=True)
    with pytest.raises(ValueError, match="m4-int8-tiles"):
        load_backend(tmp_path, backend=backend, mlx_bits=bits, m4_int8_tiles=True)
    with pytest.raises(ValueError, match="m4-compact"):
        load_backend(tmp_path, backend=backend, mlx_bits=bits, m4_compact=True)
    with pytest.raises(ValueError, match="m4-experimental"):
        load_backend(tmp_path, backend=backend, mlx_bits=bits, m4_experimental=True)
    with pytest.raises(ValueError, match="m4-ring"):
        load_backend(tmp_path, backend=backend, mlx_bits=bits, m4_ring=True)
    with pytest.raises(ValueError, match="Choose"):
        load_backend(tmp_path, backend=backend, mlx_bits=bits, m4_ring=True, m4_experimental=True)


@pytest.mark.skipif(
    "mlx-compact" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 Metal runtime",
)
@pytest.mark.parametrize("k", [1024, 2048, 3072])
def test_compact_projections_share_interleaved_buffers_for_all_row_counts(k):
    import mlx.core as mx
    import mlx.nn as nn

    from voxstreamkit.backends.mlx_tiles import CompactLinear, interleave

    mx.random.seed(31)
    layer = nn.QuantizedLinear(k, 64, bias=False, group_size=64, bits=8)
    w = mx.random.normal((64, k), dtype=mx.float16)
    layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=64, bits=8)
    dense = mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=64, bits=8)
    op = CompactLinear(interleave(layer))
    assert not hasattr(op, "original")
    parts = op.split([32, 48])
    with pytest.raises(ValueError, match="16-channel"):
        op.split([31])
    for m in (1, 2, 3, 4, 5, 9, 15, 16, 19, 33):
        x = mx.random.normal((1, m, k * 2), dtype=mx.float16)[..., ::2]
        y = op(x)
        expected = x.astype(mx.float32) @ dense.astype(mx.float32).T
        error = mx.linalg.norm(y - expected) / mx.linalg.norm(expected)
        assert error.item() < 0.001
        assert mx.array_equal(y, mx.concatenate([p(x) for p in parts], axis=-1)).item()
    x = mx.random.normal((3, 2, k), dtype=mx.float16)
    assert mx.array_equal(op(x), op(x.reshape(6, k)).reshape(3, 2, 64)).item()
    with pytest.raises(ValueError, match="FP16"):
        op(x.astype(mx.float32))


@pytest.mark.skipif(
    "mlx-tiles" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 Metal runtime",
)
@pytest.mark.parametrize("k", [1024, 2048, 3072])
def test_native_wide_tiles_preserve_narrow_tile_reduction(k):
    import mlx.core as mx
    import mlx.nn as nn

    from voxstreamkit.backends.mlx_tiles import _MATMUL, _matmul, interleave

    mx.random.seed(201)
    n = 96
    layer = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=8)
    w = mx.random.normal((n, k), dtype=mx.float16)
    layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=64, bits=8)
    buffers = interleave(layer)
    for m in (5, 7, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 49, 56, 57, 91, 128, 433):
        x = mx.random.normal((1, m, k), dtype=mx.float16)
        expected = _matmul(x, buffers, k, n)
        for tm in (1, 2):
            actual = _MATMUL(
                inputs=[x, *buffers],
                grid=(n, (m + 8 * tm - 1) // (8 * tm), 1),
                threadgroup=(32, 1, 1),
                template=[("K", k), ("N", n), ("TM", tm), ("TN", 2)],
                output_shapes=[(m, n)],
                output_dtypes=[mx.float16],
            )[0]
            assert mx.array_equal(expected[0], actual).item()


@pytest.mark.skipif(
    "mlx-tiles" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 Metal runtime",
)
def test_tiled_matmul_groups_tails_and_native_fallback():
    import mlx.core as mx
    import mlx.nn as nn

    from voxstreamkit.backends.mlx_tiles import TiledLinear

    mx.random.seed(13)
    k, n = 192, 48
    layer = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=8)
    w = mx.random.normal((n, k), dtype=mx.float16)
    layer.weight, layer.scales, layer.biases = mx.quantize(w, group_size=64, bits=8)
    tiled = TiledLinear(layer)
    ref = mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=64, bits=8)
    for m in (16, 17, 24, 31, 32, 49):
        x = mx.random.normal((1, 2 * m, k), dtype=mx.float16)[:, ::2]
        y = tiled(x)
        assert y.shape == (1, m, n) and y.dtype == mx.float16
        expected = x.astype(mx.float32) @ ref.astype(mx.float32).T
        rel = mx.linalg.norm(y - expected) / mx.linalg.norm(expected)
        assert rel.item() < 0.001

    for shape in ((1, 1, k), (1, 4, k), (1, 15, k), (2, 16, k), (32, k)):
        x = mx.random.normal(shape, dtype=mx.float16)
        assert mx.array_equal(tiled(x), layer(x)).item()
    with pytest.raises(ValueError, match="input channels"):
        tiled(mx.zeros((1, 16, k + 1), dtype=mx.float16))
    with pytest.raises(ValueError, match="affine INT8"):
        TiledLinear(nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=4))
    layer.scales = layer.scales.astype(mx.float32)
    with pytest.raises(ValueError, match="layout"):
        TiledLinear(layer)


@pytest.mark.skipif(
    "mlx-m4" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 Metal runtime",
)
def test_m4_rotary_insertion_on_identical_projection_rows():
    from types import SimpleNamespace

    import mlx.core as mx

    from voxstreamkit.backends.mlx_m4 import Layout, M4Fusion
    from voxstreamkit.decoding import LMRequest, TextKV

    mx.random.seed(85)

    def samples(*shape):
        return mx.random.normal(shape, dtype=mx.float16)

    def rotate(x, offset):
        return mx.fast.rope(x, 128, traditional=False, base=1_000_000, scale=1, offset=offset)

    # Reuse two distinct snapshots with different shifts. The middle request
    # is a plain continuation with a substantially longer history.
    requests, spans, rows = [], [], 0
    for offset, front, past, delta, tail in [
        (20, 7, 4, 2, 8),
        (257, 1, 0, 0, 0),
        (9, 11, 6, 5, 12),
    ]:
        pair = (samples(1, 8, past, 128), samples(1, 8, past, 128)) if past else None
        snapshot = TextKV(offset + front - delta, (5,) * past, [pair]) if past else None
        requests.append(
            LMRequest(
                [SimpleNamespace(offset=offset)],
                (),
                range(front - 1),
                (2,) * (tail + 1),
                preview=snapshot,
            )
        )
        spans.append(slice(rows, rows + front + tail))
        rows += front + tail

    f = M4Fusion(SimpleNamespace(layers=[], parameters=lambda: {}))
    packed = samples(1, rows, 4096)
    f.qkv.append(lambda _: packed)
    a = SimpleNamespace(
        q_norm=SimpleNamespace(weight=samples(128)), k_norm=SimpleNamespace(weight=samples(128))
    )
    result = f.project(0, a, packed, Layout(requests, spans, 1))
    q, k, v = mx.split(packed, [2048, 3072], axis=-1)
    q = mx.fast.rms_norm(q.reshape(1, rows, 16, 128), a.q_norm.weight, 1e-6).transpose(0, 2, 1, 3)
    k = mx.fast.rms_norm(k.reshape(1, rows, 8, 128), a.k_norm.weight, 1e-6).transpose(0, 2, 1, 3)
    v = v.reshape(1, rows, 8, 128).transpose(0, 2, 1, 3)
    qs, ks, vs = [], [], []
    for req, span in zip(requests, spans, strict=True):
        offset = req.cache[0].offset
        cut = span.start + len(req.audio) + 1
        qs.append(rotate(q[:, :, span.start : cut], offset))
        ks.append(rotate(k[:, :, span.start : cut], offset))
        vs.append(v[:, :, span.start : cut])
        if req.preview:
            start = offset + cut - span.start
            old_k, old_v = req.preview.layers[0]
            shifted = rotate(old_k.reshape(1, -1, 1, 128), start - req.preview.start)
            ks.append(shifted.reshape(old_k.shape))
            vs.append(old_v)
            end = start + len(req.preview.ids)
            qs.append(rotate(q[:, :, cut : span.stop], end))
            ks.append(rotate(k[:, :, cut : span.stop], end))
            vs.append(v[:, :, cut : span.stop])
    for actual, parts in zip(result, (qs, ks, vs), strict=True):
        assert mx.array_equal(actual, mx.concatenate(parts, axis=2)).item()


@pytest.mark.skipif(
    "mlx-translation" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 translation runtime",
)
def test_translation_verifies_draft_and_rewinds_the_rejected_suffix():
    import mlx.core as mx

    from voxstreamkit.backends.mlx_translation import M4Translator

    class Model:
        layers = [None, None]

        def __call__(self, prompt, cache):
            assert prompt.tolist() == [[40, 41]]
            for kv in cache:
                kv.offset = prompt.size

    decoder = M4Translator.__new__(M4Translator)
    decoder.model = Model()
    offsets = []
    expected = list(range(1, 11))

    def step(tokens, cache):
        start = cache[0].offset - 2
        offsets.append((start, tokens.size))
        for kv in cache:
            assert kv.offset == start + 2
            kv.offset += tokens.size
        return mx.array((expected + [0] * 10)[start : start + tokens.size])

    decoder.step = step
    prompt = [40, 41, 42]
    # Guess 3 diverges. At the next single-token decode both layers must
    # have dropped the four speculative positions 3..6 from their cache.
    assert decoder.generate(prompt, [1, 2, 88, 89, 90, 91], {0}, lambda: False) == expected
    assert offsets[:3] == [(0, 1), (1, 6), (3, 1)]
    for draft in ([], [80, 2], expected, expected + [0, 9, 9, 9]):
        assert decoder.generate(prompt, draft, {0}, lambda: False) == expected
    assert decoder.generate(prompt, expected, {0}, lambda: True) is None
    with pytest.raises(RuntimeError, match="budget"):
        decoder.generate(prompt, expected, {0}, lambda: False, limit=4)


@pytest.mark.skipif(
    "mlx-translation" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 translation runtime",
)
def test_local_translation_rewinds_pipeline_and_blocks_only_the_rejected_id():
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from voxstreamkit.backends.mlx_translation import M4Translator

    decoder = M4Translator.__new__(M4Translator)
    seen = []

    def step(tokens, cache, *, reject):
        seen.append((tokens.item(), reject, [kv.offset for kv in cache]))
        for kv in cache:
            kv.offset += 1
        return mx.array([tokens.item() + 2])

    decoder.step = step
    prompt = 28
    answer = [11, 12, 13, 14]
    layers = [KVCache(), KVCache()]
    for kv in layers:
        kv.offset = prompt + len(answer) + 1  # EOS already stepped into the cache.
    result = decoder.repair(
        layers,
        prompt,
        answer,
        2,
        {0},
        lambda: False,
        lambda ids: "repaired" if ids == [14, 16] else "",
    )
    assert result == "repaired"
    assert seen == [(12, 13, [29, 29]), (14, None, [30, 30])]
    assert decoder.repair(layers, prompt, answer, 2, {0}, lambda: False, str) == ""
    assert len(seen) == 2  # The consumed trace no longer covers the old output.
    for kv in layers:
        kv.offset = prompt + len(answer)
    assert decoder.repair(layers, prompt, answer, 1, {0}, lambda: True, str) is None
    assert len(seen) == 2
    for kv in layers:
        kv.offset = prompt + len(answer)
    assert decoder.repair(layers, prompt, answer, 1, {0}, lambda: False, lambda _: "") == ""
    assert len(seen) == 10

    def verify(tokens, cache, *, reject):
        block = tokens.tolist()
        seen.append((block, reject, [kv.offset for kv in cache]))
        for kv in cache:
            kv.offset += len(block)
        return mx.array([t + 2 for t in block])

    decoder.step = verify
    for kv in layers:
        kv.offset = prompt + len(answer) + 1
    assert decoder.repair(layers, prompt, answer, 0, {0}, lambda: False, str) == ""
    result = decoder.repair(
        layers,
        prompt,
        answer,
        0,
        {0},
        lambda: False,
        lambda ids: "ok" if ids == [22, 24, 26] else "",
        prompt_token=20,
        draft=[22, 99, 13, 12, 11, 10, 9],
    )
    assert result == "ok"
    assert seen[10:] == [
        ([20, 22, 99, 13, 12, 11], 11, [27, 27]),
        ([24], None, [29, 29]),
    ]
