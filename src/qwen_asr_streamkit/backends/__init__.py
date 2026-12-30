"""Load only the requested runtime. No model downloads during inference."""

import platform
from importlib.util import find_spec
from pathlib import Path

from ..decoding import Backend


def resolve_backend(backend: str, device: str) -> str:
    if backend != "auto":
        return backend
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    return "mlx" if apple and device == "auto" and find_spec("mlx_lm") is not None else "torch"


def load_backend(
    model_dir: str | Path,
    *,
    backend: str = "auto",
    device: str = "auto",
    language: str = "zh",
    context: str = "",
    mlx_bits: int | None = None,
    mlx_cache_mib: int | None = None,
    m4_fusion: bool = False,
    m4_int8_tiles: bool = False,
    m4_compact: bool = False,
    m4_experimental: bool = False,
    m4_ring: bool = False,
) -> Backend:
    from .mlx_pack import FILE

    path = Path(model_dir).expanduser()
    packed = (path / FILE).is_file()
    if packed and (path / "model.safetensors").is_file():
        raise ValueError("Use separate directories for the HF and packed MLX weights")
    for name in ("config.json", "tokenizer.json", FILE if packed else "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {path / name}. Specify a local Qwen3-ASR-hf model.")
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    backend = resolve_backend(backend, device)
    if packed:
        if backend != "mlx" or mlx_bits not in (None, 8):
            raise ValueError(
                "Packed MLX INT8 weights require MLX and 8 bits; use HF for other backends"
            )
        mlx_bits = 8
    if m4_ring and m4_experimental:
        raise ValueError("Choose --m4-ring or --m4-experimental")
    m4_compact = m4_compact or m4_experimental or m4_ring
    m4_int8_tiles = m4_int8_tiles or m4_compact
    m4_fusion = m4_fusion or m4_int8_tiles
    if m4_fusion and (backend != "mlx" or mlx_bits != 8):
        if m4_ring:
            flag = "--m4-ring"
        elif m4_experimental:
            flag = "--m4-experimental"
        elif m4_compact:
            flag = "--m4-compact"
        else:
            flag = "--m4-int8-tiles" if m4_int8_tiles else "--m4-fusion"
        raise ValueError(f"{flag} requires --backend mlx --mlx-bits 8")

    if backend == "mlx":
        if device != "auto":
            raise ValueError("MLX uses the Apple GPU. --device selects a PyTorch device.")
        if not apple or find_spec("mlx_lm") is None:
            raise RuntimeError("MLX needs Apple Silicon and the qwen-asr-streamkit[mlx] extra")
        import mlx.core as mx

        if mlx_cache_mib is not None:
            if mlx_cache_mib < 0:
                raise ValueError("mlx_cache_mib must be non-negative")
            # Process-wide MLX allocator setting. Library callers must opt in.
            mx.set_cache_limit(mlx_cache_mib * 1024**2)
        options = dict(
            m4_fusion=m4_fusion,
            m4_int8_tiles=m4_int8_tiles,
            m4_compact=m4_compact,
            m4_experimental=m4_experimental,
            m4_ring=m4_ring,
        )
        if packed:
            from concurrent.futures import ThreadPoolExecutor

            from .mlx_pack import read

            # Overlap disk I/O with the first import of MLX-LM and Transformers.
            # Keep all Metal work on the caller's model thread.
            with ThreadPoolExecutor(max_workers=1) as reader:
                future = reader.submit(read, path / FILE)
                from .mlx_backend import MLXBackend

                return MLXBackend(path, language, context, mlx_bits, **options, preload=future)
        from .mlx_backend import MLXBackend

        return MLXBackend(path, language, context, mlx_bits, **options)
    if backend == "torch":
        if mlx_bits is not None:
            raise ValueError("--mlx-bits requires the MLX backend")
        if find_spec("torch") is None or find_spec("transformers") is None:
            raise RuntimeError("Install qwen-asr-streamkit[torch] to use the torch backend")
        from .torch_backend import TorchBackend

        return TorchBackend(path, language, context, device)
    raise ValueError(f"Unknown backend {backend!r}")
