"""Load only the requested runtime. No model downloads during inference."""

import platform
from importlib.util import find_spec
from pathlib import Path

from ..decoding import Backend


def load_backend(
    model_dir: str | Path,
    *,
    backend: str = "auto",
    device: str = "auto",
    language: str = "zh",
    context: str = "",
    mlx_bits: int | None = None,
    mlx_cache_mib: int | None = None,
) -> Backend:
    path = Path(model_dir).expanduser()
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {path / name}. Specify a local Qwen3-ASR-hf model.")
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    if backend == "auto":
        use_mlx = apple and device == "auto" and find_spec("mlx_lm") is not None
        backend = "mlx" if use_mlx else "torch"

    if backend == "mlx":
        if device != "auto":
            raise ValueError("MLX uses the Apple GPU. --device selects a PyTorch device.")
        if not apple or find_spec("mlx_lm") is None:
            raise RuntimeError("MLX needs Apple Silicon and the qwen-asr-streamkit[mlx] extra")
        if mlx_cache_mib is not None:
            if mlx_cache_mib < 0:
                raise ValueError("mlx_cache_mib must be non-negative")
            import mlx.core as mx

            # Process-wide MLX allocator setting. Library callers must opt in.
            mx.set_cache_limit(mlx_cache_mib * 1024**2)
        from .mlx_backend import MLXBackend

        return MLXBackend(path, language, context, mlx_bits)
    if backend == "torch":
        if mlx_bits is not None:
            raise ValueError("--mlx-bits requires the MLX backend")
        if find_spec("torch") is None or find_spec("transformers") is None:
            raise RuntimeError("Install qwen-asr-streamkit[torch] to use the torch backend")
        from .torch_backend import TorchBackend

        return TorchBackend(path, language, context, device)
    raise ValueError(f"Unknown backend {backend!r}")
