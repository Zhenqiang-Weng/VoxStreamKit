"""Per-window encoder state. No tensors are shared by unrelated audio streams."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EncoderCache:
    mode: str
    processed: int = 0
    commit: bool = False
    log_mel: np.ndarray | None = None
    blocks: np.ndarray | None = None
    cnn: Any = None
    layers: list[tuple[Any, Any]] = field(default_factory=list)
    mel_hits: int = 0
    cnn_hits: int = 0
    kv_hits: int = 0
    capture: bool = False

    def preview(self, refresh: bool):
        """Use the last full confirmation only until the next exact encoder pass."""
        self.capture = refresh and not self.commit
        if refresh or self.commit:
            self.layers.clear()
        elif self.layers:
            self.kv_hits = self.layers[0][0].shape[-2]

    def begin(self, samples: np.ndarray, seal: bool) -> np.ndarray:
        self.mel_hits = self.cnn_hits = self.kv_hits = 0
        self.commit = seal
        if self.mode != "block":
            return samples
        # A preview (<1 second) must not permanently consume 7 padded positions.
        # Re-encode the unfinished block on its next update and commit exactly once.
        self.commit = seal or samples.size % 16000 == 0
        self.kv_hits = self.layers[0][0].shape[-2] if self.layers else 0
        remaining = samples[self.processed :]
        if self.commit:
            self.processed = samples.size
        return remaining

    def unchanged_blocks(self, blocks: np.ndarray) -> int:
        """Compare AFTER global mel clipping and padding, before batching changed blocks."""
        n = 0
        if self.mode == "exact" and self.blocks is not None:
            for old, new in zip(self.blocks, blocks, strict=False):
                if not np.array_equal(old, new):
                    break
                n += 1
        return n

    def merge_convolution(self, blocks, n, suffix, concatenate):
        if self.mode != "exact":
            return suffix
        self.cnn_hits = n
        if not n:
            out = suffix
        elif n == len(blocks):
            out = self.cnn[:n]
        else:
            out = concatenate([self.cnn[:n], suffix])
        self.blocks = blocks.copy()
        self.cnn = out
        return out

    def convolution(self, blocks: np.ndarray, compute, concatenate):
        n = self.unchanged_blocks(blocks)
        suffix = compute(blocks[n:]) if n < len(blocks) else None
        return self.merge_convolution(blocks, n, suffix, concatenate)

    def attention(self, index: int, keys, values, concatenate):
        """Block-causal attention. Old keys/values are read-only on preview updates."""
        if self.mode != "block" and not (self.capture or self.kv_hits):
            return keys, values
        if index < len(self.layers):
            old_k, old_v = self.layers[index]
            keys = concatenate([old_k, keys], -2)
            values = concatenate([old_v, values], -2)
        if self.commit or self.capture:
            if index == len(self.layers):
                self.layers.append((keys, values))
            else:
                self.layers[index] = (keys, values)
        return keys, values


def log_mel_frames(
    samples: np.ndarray, filters: np.ndarray, hann: np.ndarray, cache: EncoderCache | None
) -> np.ndarray:
    """Recompute the reflected right edge and apply the current window-wide floor."""
    size = len(samples)
    if size < 8000:
        samples = np.pad(samples, (0, 8000 - size))
    prev = cache.log_mel if cache is not None and cache.mode == "exact" else None
    start = 0 if prev is None else len(prev)
    signal = np.pad(samples, 200, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(signal, 400)[start * 160 :: 160][:-1]
    power = np.abs(np.fft.rfft(frames * hann)) ** 2
    raw = np.log10(np.maximum(power @ filters, 1e-10))
    if prev is not None:
        raw = np.concatenate([prev, raw])
    if cache is not None and cache.mode == "exact":
        # A frame centred at i*160 is stable if all 200 future samples exist.
        stable = max(0, (size - 200) // 160 + 1)
        cache.log_mel = raw[:stable]
        cache.mel_hits = start
    return (np.maximum(raw, raw.max() - 8) + 4) / 4
