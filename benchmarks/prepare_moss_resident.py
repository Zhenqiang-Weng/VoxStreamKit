"""Prepare a separate CPU inference directory from local MOSS Nano ONNX weights.

Only the converter imports onnx. The output contains the original FP32 weights
and must be treated as model data, never committed or attached to a release.
"""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

TTS = "MOSS-TTS-Nano-100M-ONNX"
CODEC = "MOSS-Audio-Tokenizer-Nano-ONNX"


def dense_decoder(graph, onnx):
    """Use absolute positions and one explicit causal mask for each dense block."""
    # The original decode graph broadcasts a single position over step_seq.
    # Its padding mask also assumes one new token. We never pad or batch here.
    producers = {name: node for node in graph.node for name in node.output}
    if len(graph.input) != 26 or graph.input[1].name != "past_valid_lengths":
        raise ValueError("Unexpected MOSS decode inputs")
    del graph.input[1]
    info = onnx.helper.make_tensor_value_info
    graph.input.extend(
        [
            info("positions", onnx.TensorProto.INT64, [1, "step_seq"]),
            info("blocked", onnx.TensorProto.BOOL, [1, 1, "step_seq", "total_seq"]),
        ]
    )
    rotary = attention = 0
    for node in graph.node:
        if node.op_type == "Einsum":
            cast = producers[node.input[0]]
            if cast.op_type != "Cast" or "rotary_emb" not in node.name:
                raise ValueError("Unknown rotary position graph")
            cast.input[0] = "positions"
            rotary += 1
        if node.op_type == "Softmax":
            where = producers[node.input[0]]
            if where.op_type != "Where":
                raise ValueError("Unknown attention mask graph")
            where.input[0] = "blocked"
            attention += 1
    if (rotary, attention) != (12, 12):
        raise ValueError("Expected 12 MOSS Nano transformer layers")
    needed = {item.name for item in graph.output}
    live = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            needed.update(node.input)
            live.append(node)
    del graph.node[:]
    graph.node.extend(reversed(live))


def prepare(source, destination):
    import onnx

    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        tts, codec = work / TTS, work / CODEC
        tts.mkdir()
        codec.mkdir()
        for name in ("browser_poc_manifest.json", "tokenizer.model"):
            shutil.copyfile(source / TTS / name, tts / name)
        for name in (
            "codec_browser_onnx_meta.json",
            "moss_audio_tokenizer_decode_step.onnx",
            "moss_audio_tokenizer_decode_shared.data",
            "moss_audio_tokenizer_encode.onnx",
            "moss_audio_tokenizer_encode.data",
        ):
            shutil.copyfile(source / CODEC / name, codec / name)
        # Keep a single copy of the lookup tables used by both networks.
        tables = {}
        names = ["model.transformer.wte.weight"] + [
            f"model.audio_embeddings.{i}.weight" for i in range(16)
        ]
        for suffix, kind in [("decode_step", "global"), ("local_fixed_sampled_frame", "local")]:
            model = onnx.load(source / TTS / f"moss_tts_{suffix}.onnx", load_external_data=False)
            graph = model.graph
            if kind == "global":
                dense_decoder(graph, onnx)
            weights = f"moss_tts_{kind}_shared.data"
            external = []
            keep = []
            with (source / TTS / weights).open("rb") as src, (tts / weights).open("wb") as out:
                for tensor in graph.initializer:
                    meta = {entry.key: entry for entry in tensor.external_data}
                    if (
                        not {"location", "offset", "length"}.issubset(meta)
                        or meta["location"].value != weights
                        or tensor.data_type != onnx.TensorProto.FLOAT
                    ):
                        raise ValueError("Expected external FP32 Nano weights")
                    offset = int(meta["offset"].value)
                    size = int(meta["length"].value)
                    if offset < 0 or not 0 < size <= 64 * 1024**2:
                        raise ValueError("Unexpected tensor offset or size")
                    src.seek(offset)
                    data = src.read(size)
                    if len(data) != size:
                        raise ValueError("Incomplete external weights")
                    key = tensor.name.removeprefix("core.")
                    if key in names:
                        shape = (16384 if key == names[0] else 1024, 768)
                        if tuple(tensor.dims) != shape or size != 4 * shape[0] * shape[1]:
                            raise ValueError(f"Unexpected embedding shape for {key}")
                        if tables.setdefault(key, data) != data:
                            raise ValueError(f"Conflicting embeddings for {key}")
                        graph.input.append(
                            onnx.helper.make_tensor_value_info(tensor.name, tensor.data_type, shape)
                        )
                        external.append(key)
                    else:
                        meta["offset"].value = str(out.tell())
                        out.write(data)
                        keep.append(tensor)
            if set(external) != set(names if kind == "global" else names[:-1]):
                raise ValueError(f"Unsupported {kind} embedding layout")
            del graph.initializer[:]
            graph.initializer.extend(keep)
            path = tts / f"voxstreamkit_{kind}.onnx"
            onnx.save(model, path)
            onnx.checker.check_model(str(path))
        with (tts / "voxstreamkit_embeddings.f32").open("wb") as target:
            for name in names:
                target.write(tables[name])
        work.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    prepare(args.source, args.destination)
