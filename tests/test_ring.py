"""Numerical checks on M4 for the circular KV cache and blocked attention."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    "mlx-ring" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in M4 Metal runtime",
)


def test_initial_prompt_is_private_to_each_empty_ring():
    import mlx.core as mx

    from voxstreamkit.backends.mlx_backend import MLXBackend
    from voxstreamkit.decoding import Decoder

    model = MLXBackend.__new__(MLXBackend)
    model.m4_ring = True
    model.lm = SimpleNamespace(layers=[None, None])
    head = (14, 20, 21)
    model.prompt = SimpleNamespace(before_audio=head)
    origin = model.new_cache()
    tokens = mx.ones((1, 8, len(head), 128), dtype=mx.float16)
    for layer in origin:
        layer.append(tokens, -tokens)
    model._prompt_kv = model.snapshot(origin, 0, head)
    left, right = Decoder(model), Decoder(model)
    assert left.has_head and right.has_head
    assert left.cached_audio == right.cached_audio == 0
    assert not model.seed_prompt(left.cache)
    model.crop(left.cache, 0)
    for layer in left.cache:
        layer.append(-tokens, tokens)
    other = model.new_cache()
    assert model.seed_prompt(other)
    for cache in (right.cache, other):
        for layer in cache:
            assert layer.offset == len(head)
            assert mx.array_equal(layer.keys, tokens).item()
            assert mx.array_equal(layer.values, -tokens).item()
    model.prompt.before_audio = (14, 19, 21)
    assert not Decoder(model).has_head


@pytest.mark.parametrize(
    "origin,old,front,gap,tail",
    [
        (416, 107, 8, 11, 13),
        (0, 45, 5, 65, 20),
        (416, 302, 0, 0, 1),
        (416, 119, 2, 11, 2),
        (416, 118, 0, 0, 93),
        (0, 251, 0, 0, 11),
        (416, 115, 3, 17, 1),
    ],
)
def test_blocked_matches_explicit_gqa(origin, old, front, gap, tail):
    import mlx.core as mx

    from voxstreamkit.backends.mlx_ring import RingAttention, RingKV

    mx.random.seed(42)
    layer = RingKV(origin=origin)
    n = front + tail
    # Mimic a view inside a packed batch, including a nontrivial head stride.
    q = mx.random.normal((1, 16, n + 6, 128), dtype=mx.float16)[:, :, 2 : n + 2]
    k, v = [mx.random.normal((1, 8, old + n + gap, 128), dtype=mx.float16) for _ in range(2)]
    layer.append(k[:, :, :old], v[:, :, :old])
    attend = RingAttention([layer], n + gap, front, gap)
    layer.append(k[:, :, old:], v[:, :, old:])
    scale = 128**-0.5
    result = attend(layer, q, scale)
    pos = mx.arange(n)
    mask = mx.arange(k.shape[2])[None, :] <= (old + pos + (pos >= front) * gap)[:, None]
    reference = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    assert mx.array_equal(layer.keys, k).item() and mx.array_equal(layer.values, v).item()
    np.testing.assert_allclose(np.asarray(result), np.asarray(reference), atol=0.002, rtol=0.002)
    last = attend(layer, q[:, :, -1:], scale, suffix=True)
    np.testing.assert_allclose(
        np.asarray(last), np.asarray(reference[:, :, -1:]), atol=0.002, rtol=0.002
    )


def test_staged_ownership_survives_two_wraps_and_crop():
    import mlx.core as mx

    from voxstreamkit.backends.mlx_ring import RingCache, RingKV

    def append(c, n, value):
        x = mx.full((1, 8, n, 128), value, mx.float16)
        c.append(x, -x)

    current = RingCache([RingKV()])
    arena = current[0].storage
    append(current[0], 300, 1)
    for i in range(1, 11):
        next_window = current.stage_overlap()
        other = next_window[0]
        assert other.storage is arena
        append(other, 56, i + 1)
        append(current[0], 90, -100)
        current[0].trim(90)
        append(other, 52, i + 1)
        assert mx.all(current[0].keys == i).item()
        assert mx.all(current[0].values == -i).item()
        current = current.rollover(next_window)
        assert current[0].storage is arena and current[0].offset == 108
        append(current[0], 192, i + 1)
        assert mx.all(current[0].keys == i + 1).item()
        assert mx.all(current[0].values == -(i + 1)).item()


def test_storage_partitions_require_aligned_matrix_reads():
    from voxstreamkit.backends.mlx_ring import RingKV

    with pytest.raises(ValueError, match="aligned"):
        RingKV(origin=543)
    with pytest.raises(ValueError, match="limit"):
        RingKV(limit=545)


@pytest.mark.parametrize("overflow", ["active", "staged"])
def test_ring_detaches_before_any_write_crosses_a_live_partition(overflow):
    import mlx.core as mx

    from voxstreamkit.backends.mlx_ring import RingCache, RingKV

    x = mx.ones((1, 8, 400, 128), mx.float16)
    old = RingCache([RingKV(origin=416)])
    old[0].append(x, -x)
    new = old.stage_overlap()
    new[0].append(-x[:, :, :100], x[:, :, :100])
    if overflow == "active":
        old[0].append(x, -x)
    else:
        new[0].append(-x, x)
    assert old[0].storage is not new[0].storage
    assert old[0].offset == (800 if overflow == "active" else 400)
    assert new[0].offset == (500 if overflow == "staged" else 100)
    assert mx.all(old[0].keys == 1).item() and mx.all(old[0].values == -1).item()
    assert mx.all(new[0].keys == -1).item() and mx.all(new[0].values == 1).item()
    current = old.rollover(new)
    current[0].append(-x, x)
    assert mx.all(current[0].keys == -1).item() and mx.all(current[0].values == 1).item()


def test_ring_unprepared_reset_realigns_partially_consumed_probe():
    import mlx.core as mx

    from voxstreamkit.backends.mlx_ring import RingCache, RingKV

    x = mx.ones((1, 8, 550, 128), mx.float16)
    layers = RingCache([RingKV(), RingKV()])
    layers[0].append(x, x)
    layers[1].append(x[:, :, :50], x[:, :, :50])
    current = layers.rollover(None)
    assert current[0].origin == current[1].origin
    for layer in current:
        assert layer.offset == 0 and layer.limit == RingKV.capacity
        layer.append(-x[:, :, :50], -x[:, :, :50])
        assert mx.all(layer.keys == -1).item()


def test_snapshot_across_ring_tail_survives_speculative_overwrite():
    import mlx.core as mx

    from voxstreamkit.backends.mlx_backend import MLXBackend
    from voxstreamkit.backends.mlx_ring import RingCache, RingKV

    layer = RingKV(origin=416)
    cache = RingCache([layer])
    x = mx.broadcast_to(mx.arange(150, dtype=mx.float16)[None, None, :, None], (1, 8, 150, 128))
    layer.append(x, -x)
    # The snapshot crosses slot 543. Don't synchronize before replacing all
    # the copied positions with a new token sequence.
    snap = MLXBackend.snapshot(cache, 120, tuple(range(20)))
    layer.trim(30)
    layer.append(-x[:, :, :30], x[:, :, :30])
    keys, values = snap.layers[0]
    assert mx.array_equal(keys, x[:, :, 120:140]).item()
    assert mx.array_equal(values, -x[:, :, 120:140]).item()
    assert mx.array_equal(layer.keys[:, :, 120:], -x[:, :, :30]).item()
