"""One-time MLX INT8 export. Keep the HF directory untouched and tensors in inference order."""

import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

FILE = "streamkit-int8.safetensors"
META = {"format": "streamkit-mlx-v1", "bits": "8", "group_size": "64", "mode": "affine"}
FIELDS = ("weight", "scales", "biases")
DTYPES = {"F16": np.dtype("<f2"), "U32": np.dtype("<u4")}


def schema(config):
    """Physical layout of the encoder, tied embedding and each decoder block."""
    a, t = config["audio_config"], config["text_config"]
    d, c, f = a["d_model"], a["downsample_hidden_size"], a["encoder_ffn_dim"]
    hidden, mid, head = t["hidden_size"], t["intermediate_size"], t["head_dim"]
    q, kv = t["num_attention_heads"] * head, t["num_key_value_heads"] * head
    spec = {}

    def fp(name, *shape, bias=False):
        spec[name + ".weight"] = ("F16", shape)
        if bias:
            spec[name + ".bias"] = ("F16", shape[:1])

    def linear(name, rows, cols):
        if cols % 64:
            raise ValueError("INT8 affine groups need a multiple of 64 input channels")
        spec[name + ".weight"] = ("U32", (rows, cols // 4))
        for field in ("scales", "biases"):
            spec[name + "." + field] = ("F16", (rows, cols // 64))

    for i in range(1, 4):
        fp(f"audio.conv2d{i}", c, 3, 3, 1 if i == 1 else c, bias=True)
    fp("audio.conv_out", d, c * ((a["num_mel_bins"] + 7) // 8))
    for i in range(a["encoder_layers"]):
        prefix = f"audio.layers.{i}."
        fp(prefix + "self_attn_layer_norm", d, bias=True)
        fp(prefix + "self_attn.qkv", 3 * d, d, bias=True)
        fp(prefix + "self_attn.out_proj", d, d, bias=True)
        fp(prefix + "final_layer_norm", d, bias=True)
        fp(prefix + "fc1", f, d, bias=True)
        fp(prefix + "fc2", d, f, bias=True)
    fp("audio.ln_post", d, bias=True)
    fp("audio.projector.linear_1", d, d, bias=True)
    fp("audio.projector.linear_2", hidden, d, bias=True)
    linear("embed_tokens", t["vocab_size"], hidden)
    for i in range(t["num_hidden_layers"]):
        prefix = f"layers.{i}."
        fp(prefix + "input_layernorm", hidden)
        linear(prefix + "self_attn.qkv", q + 2 * kv, hidden)
        fp(prefix + "self_attn.q_norm", head)
        fp(prefix + "self_attn.k_norm", head)
        linear(prefix + "self_attn.o_proj", hidden, q)
        fp(prefix + "post_attention_layernorm", hidden)
        linear(prefix + "mlp.gate_up", 2 * mid, hidden)
        linear(prefix + "mlp.down_proj", hidden, mid)
    fp("norm", hidden)
    return spec


def groups(config):
    t = config["text_config"]
    q = t["num_attention_heads"] * t["head_dim"]
    k = t["num_key_value_heads"] * t["head_dim"]
    for i in range(t["num_hidden_layers"]):
        yield f"layers.{i}.self_attn.", "qkv", ("q", "k", "v"), [q, q + k]
        yield f"layers.{i}.mlp.", "gate_up", ("gate", "up"), [t["intermediate_size"]]


def tensors(model):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    data = dict(tree_flatten(model.lm.parameters()))
    data.update({"audio." + key: value for key, value in model.encoder.w.items()})
    for prefix, group, parts, _ in groups(model.config):
        for field in FIELDS:
            rows = [data.pop(prefix + p + "_proj." + field) for p in parts]
            data[prefix + group + "." + field] = mx.concatenate(rows)
    mx.eval(data)
    return data


def validate(data, spec):
    if data.keys() != spec.keys():
        raise ValueError(f"Unexpected INT8 tensor names: {sorted(data.keys() ^ spec.keys())[:5]}")
    for name, (dtype, shape) in spec.items():
        value = data[name]
        if value.shape != shape or np.asarray(value).dtype != DTYPES[dtype]:
            raise ValueError(f"Unexpected INT8 tensor shape or type for {name}")


def write_weights(path, data, spec):
    """Write a standard safetensors header; key-sorting writers reorder the payload."""
    validate(data, spec)
    offset = 0
    header = {"__metadata__": META}
    for name, (dtype, shape) in spec.items():
        end = offset + data[name].size * DTYPES[dtype].itemsize
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-(8 + len(raw)) % 16384)
    with path.open("xb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for name in spec:
            out.write(memoryview(np.ascontiguousarray(data[name])).cast("B"))
        out.flush()
        os.fsync(out.fileno())


def export(source, output):
    from . import load_backend

    source, output = Path(source).expanduser(), Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if (source / FILE).exists():
        raise ValueError("Pack the original HF checkpoint, not an existing INT8 export")
    model = load_backend(source, backend="mlx", mlx_bits=8, mlx_cache_mib=128)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mlx-pack-") as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        for name in ("config.json", "tokenizer.json"):
            shutil.copyfile(source / name, stage / name)
        write_weights(stage / FILE, tensors(model), schema(model.config))
        stage.rename(output)
    return output / FILE


def read(path):
    """Materialize on CPU before any Metal work, even on a slow external drive."""
    import mlx.core as mx

    start = perf_counter()
    with path.open("rb") as src:
        data, metadata = mx.load(src, format="safetensors", stream=mx.cpu, return_metadata=True)
        if metadata != META:
            raise ValueError("Unsupported VoxStreamKit INT8 layout; re-export from the HF weights")
        mx.eval(data)
    return data, perf_counter() - start


def unpack(data, config):
    """Expose standard MLX projections as views of the fused decoder buffers."""
    import mlx.core as mx

    validate(data, schema(config))
    audio = {k[6:]: data.pop(k) for k in list(data) if k.startswith("audio.")}
    packed = {}
    for prefix, group, parts, cuts in groups(config):
        name = prefix + group
        fields = packed[name] = {}
        for field in FIELDS:
            values = fields[field] = data.pop(name + "." + field)
            for part, view in zip(parts, mx.split(values, cuts), strict=True):
                data[prefix + part + "_proj." + field] = view
    return audio, list(data.items()), packed
