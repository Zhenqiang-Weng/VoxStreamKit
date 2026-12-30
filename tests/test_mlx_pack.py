"""Small, deterministic checks for the MLX archive and loader selection."""

import json
import os
import struct

import numpy as np
import pytest

from qwen_asr_streamkit import load_backend
from qwen_asr_streamkit.backends import mlx_pack as pack


def config():
    return {
        "audio_config": dict(
            d_model=8,
            downsample_hidden_size=2,
            encoder_ffn_dim=16,
            encoder_layers=2,
            num_mel_bins=16,
        ),
        "text_config": dict(
            hidden_size=64,
            intermediate_size=128,
            head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=16,
        ),
    }


def synthetic():
    return {
        name: np.arange(np.prod(shape), dtype=np.float32).astype(pack.DTYPES[dtype]).reshape(shape)
        for name, (dtype, shape) in pack.schema(config()).items()
    }


def test_ordered_safetensors_format(tmp_path):
    data = synthetic()
    target = tmp_path / pack.FILE
    pack.write_weights(target, dict(reversed(data.items())), pack.schema(config()))
    with target.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        assert header.pop("__metadata__") == pack.META
        assert f.tell() % 16384 == 0
        names = list(header)
        assert names.index("audio.conv2d1.weight") < names.index("embed_tokens.weight")
        assert names.index("layers.0.mlp.down_proj.weight") < names.index(
            "layers.1.input_layernorm.weight"
        )
        q = names.index("layers.0.self_attn.qkv.weight")
        assert names[q : q + 3] == ["layers.0.self_attn.qkv." + k for k in pack.FIELDS]
        for name, value in data.items():
            start, end = header[name]["data_offsets"]
            assert f.tell() == size + 8 + start
            assert f.read(end - start) == value.tobytes()
        assert f.read(1) == b""


def test_invalid_pack_never_overwrites_existing_output(tmp_path):
    with pytest.raises(FileExistsError):
        pack.export(tmp_path / "missing", tmp_path)
    data = synthetic()
    spec = pack.schema(config())
    with pytest.raises(ValueError, match="shape or type"):
        pack.validate({**data, "norm.weight": data["norm.weight"].astype(np.float32)}, spec)
    with pytest.raises(ValueError, match="shape or type"):
        pack.validate({**data, "norm.weight": data["norm.weight"][:1]}, spec)
    del data["norm.weight"]
    with pytest.raises(ValueError, match="tensor names"):
        pack.validate(data, spec)


def test_export_failure_does_not_publish_partial_directory(tmp_path, monkeypatch):
    from qwen_asr_streamkit import backends

    src, dst = tmp_path / "hf", tmp_path / "out"
    src.mkdir()
    for name in ("config.json", "tokenizer.json"):
        (src / name).write_text("{}")
    monkeypatch.setattr(backends, "load_backend", lambda *a, **kw: object())

    def fail(model):
        raise OSError("No space")

    monkeypatch.setattr(pack, "tensors", fail)
    with pytest.raises(OSError, match="No space"):
        pack.export(src, dst)
    assert list(tmp_path.iterdir()) == [src]


def test_packed_precision_is_explicit_and_cannot_shadow_hf(tmp_path):
    for name in (pack.FILE, "config.json", "tokenizer.json"):
        (tmp_path / name).touch()
    for args in (dict(backend="torch"), dict(backend="mlx", mlx_bits=4)):
        with pytest.raises(ValueError, match="Packed MLX INT8"):
            load_backend(tmp_path, **args)
    with pytest.raises(ValueError, match="original HF"):
        pack.export(tmp_path, tmp_path / "nested")
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="separate directories"):
        load_backend(tmp_path, backend="mlx")


@pytest.mark.skipif(
    "mlx-m4" not in os.getenv("QWEN_ASR_STREAMKIT_TEST_DEVICES", "").split(","),
    reason="Requires the opt-in Apple GPU test runtime",
)
def test_mlx_reads_split_and_combined_views(tmp_path):
    import mlx.core as mx

    target = tmp_path / pack.FILE
    original = synthetic()
    pack.write_weights(target, original, pack.schema(config()))
    data, _ = pack.read(target)
    audio, flat, grouped = pack.unpack(data, config())
    assert audio["conv2d1.weight"].shape == (2, 3, 3, 1)
    lm = dict(flat)
    for prefix, group, parts, _ in pack.groups(config()):
        for field in pack.FIELDS:
            joined = grouped[prefix + group][field]
            rows = [lm[prefix + p + "_proj." + field] for p in parts]
            assert mx.array_equal(mx.concatenate(rows), joined).item()
            np.testing.assert_array_equal(
                np.asarray(joined), original[prefix + group + "." + field]
            )
    bad = tmp_path / "bad.safetensors"
    mx.save_safetensors(str(bad), {"bad": mx.zeros((1,))}, metadata={"format": "wrong"})
    with pytest.raises(ValueError, match="Unsupported"):
        pack.read(bad)
