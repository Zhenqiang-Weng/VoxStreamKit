"""Qwen3-ASR's windowed, noncausal audio tower on Apple Silicon."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from transformers.audio_utils import mel_filter_bank

from ..encoder import EncoderCache, log_mel_frames
from ..stream import SAMPLE_RATE


class AudioTower:
    def __init__(
        self, config: dict, weights: dict[str, mx.array], *, prepared=False, batch_cnn=False
    ):
        self.batch_cnn = batch_cnn
        self.layers = config["encoder_layers"]
        self.heads = config["encoder_attention_heads"]
        self.dim = config["d_model"]
        self.block = 2 * config["n_window"]
        self.limit = config["n_window_infer"]
        self.bins = config["num_mel_bins"]
        self.filters = mel_filter_bank(
            201, self.bins, 0, 8000, SAMPLE_RATE, norm="slaney", mel_scale="slaney"
        ).astype(np.float32)
        self.hann = np.hanning(401)[:-1].astype(np.float32)
        half = self.dim // 2
        freq = np.exp(-math.log(10000) * np.arange(half) / (half - 1))
        phase = np.outer(np.arange((self.block + 7) // 8), freq)
        self.pos = mx.array(np.concatenate((np.sin(phase), np.cos(phase)), axis=1), mx.float16)
        if prepared:
            self.w = weights
            return

        # MLX conv2d uses OHWI and the checkpoint uses OIHW. Convert once at load.
        self.w = {key: value.astype(mx.float16) for key, value in weights.items()}
        for i in range(1, 4):
            key = f"conv2d{i}.weight"
            self.w[key] = mx.contiguous(self.w[key].transpose(0, 2, 3, 1))
        for i in range(self.layers):
            prefix = f"layers.{i}.self_attn."
            for kind in ("weight", "bias"):
                names = [prefix + part + "_proj." + kind for part in "qkv"]
                self.w[prefix + "qkv." + kind] = mx.concatenate([self.w.pop(k) for k in names])
        mx.eval(self.w, self.pos)

    def _features(self, samples, cache, *, full=False):
        mel = log_mel_frames(samples, self.filters, self.hann, cache)
        if not full and len(mel) > self.limit:
            raise ValueError("Expected at most one audio attention window")
        # CNN strides restart every 100 mel frames, including the last partial block.
        full, rem = divmod(len(mel), self.block)
        valid = full * self.pos.shape[0] + (rem + 7) // 8
        mel = np.pad(mel, ((0, -len(mel) % self.block), (0, 0)))
        blocks = mel.reshape(-1, self.block, self.bins).transpose(0, 2, 1)
        return blocks, valid

    def _linear(self, x: mx.array, key: str) -> mx.array:
        return mx.addmm(self.w[key + ".bias"], x, self.w[key + ".weight"].T)

    def _norm(self, x: mx.array, key: str) -> mx.array:
        return mx.fast.layer_norm(x, self.w[key + ".weight"], self.w[key + ".bias"], 1e-5)

    def _conv(self, blocks):
        x = mx.array(blocks[..., None], mx.float16)
        for i in range(1, 4):
            key = f"conv2d{i}"
            x = mx.conv2d(x, self.w[key + ".weight"], stride=2, padding=1)
            x = nn.gelu(x + self.w[key + ".bias"])
        # [blocks, freq, time, channels] -> [blocks, time, channels * freq]
        x = x.transpose(0, 2, 3, 1).reshape(x.shape[0], x.shape[2], -1)
        return x @ self.w["conv_out.weight"].T + self.pos

    def encode_full(self, samples: np.ndarray) -> mx.array:
        """Fresh full-utterance pass. STFT and clipping span the whole recording.

        Only the attention layers use separate inference windows. Batch the
        equal-length windows together, without padding attention in the tail.
        """
        blocks, valid = self._features(samples, None, full=True)
        x = self._conv(blocks).reshape(-1, self.dim)[:valid]
        width = self.limit // self.block * self.pos.shape[0]
        if valid <= width:
            return self._project(x, valid, None)
        end = valid - valid % width
        full = self._project(x[:end], width, None)
        if end == valid:
            return full
        return mx.concatenate([full, self._project(x[end:], valid - end, None)])

    def _frontend(self, samples, cache):
        blocks, valid = self._features(samples, cache)
        x = (
            self._conv(blocks)
            if cache is None
            else cache.convolution(blocks, self._conv, mx.concatenate)
        )
        start = cache.kv_hits if cache is not None and cache.mode == "exact" else 0
        return x.reshape(-1, self.dim)[start:valid]

    def __call__(self, samples: np.ndarray, cache: EncoderCache | None = None) -> mx.array:
        x = self._frontend(samples, cache)
        return self._project(x, len(x), cache)

    def _batch_frontend(self, requests):
        # Keep the log-mel floor and CNN cache private. Only the independent
        # 100-frame convolution blocks can share the convolution batch.
        parts, changed = [], []
        for request in requests:
            cache = request.cache
            blocks, valid = self._features(request.pcm, cache)
            n = cache.unchanged_blocks(blocks) if cache else 0
            parts.append((cache, blocks, n, valid))
            if n < len(blocks):
                changed.append(blocks[n:])
        encoded = self._conv(np.concatenate(changed)) if changed else None
        offset = 0
        for cache, blocks, n, valid in parts:
            end = offset + len(blocks) - n
            x = encoded[offset:end] if end > offset else None
            if cache:
                x = cache.merge_convolution(blocks, n, x, mx.concatenate)
            start = cache.kv_hits if cache and cache.mode == "exact" else 0
            yield x.reshape(-1, self.dim)[start:valid]
            offset = end

    def batch(self, requests):
        """Pack frames for the dense layers, never sharing attention across recordings."""
        if len(requests) < 2:
            return [self(r.pcm, r.cache) for r in requests]
        if self.batch_cnn:
            parts = list(self._batch_frontend(requests))
        else:
            parts = [self._frontend(r.pcm, r.cache) for r in requests]
        sizes = [len(x) for x in parts]
        cuts = np.cumsum(sizes[:-1]).tolist()
        x = mx.concatenate(parts)
        caches = [r.cache for r in requests]
        if min(sizes) == max(sizes) and not any(c and (c.capture or c.kv_hits) for c in caches):
            # The same shape as equal-length windows in encode_full.
            encoded = self._project(x, sizes[0], None)
        else:
            encoded = self._project(x, len(x), caches, cuts=cuts)
        return mx.split(encoded, cuts)

    def _project(self, x, valid, cache, *, cuts=None):
        windows = x.shape[0] // valid
        scale = (self.dim // self.heads) ** -0.5

        def attend(part, state, index):
            k, v = part[1], part[2]
            if state is not None:
                if state.capture:
                    k, v = mx.contiguous(k), mx.contiguous(v)
                k, v = state.attention(index, k, v, mx.concatenate)
            return mx.fast.scaled_dot_product_attention(part[0], k, v, scale=scale)

        for i in range(self.layers):
            layer = f"layers.{i}."
            h = self._norm(x, layer + "self_attn_layer_norm")
            qkv = self._linear(h, layer + "self_attn.qkv")
            qkv = qkv.reshape(windows, valid, 3, self.heads, -1).transpose(2, 0, 3, 1, 4)
            if cuts:
                parts = zip(mx.split(qkv, cuts, axis=3), cache, strict=True)
                h = mx.concatenate([attend(p, c, i) for p, c in parts], axis=2)
            else:
                h = attend(qkv, cache, i)
            h = h.transpose(0, 2, 1, 3).reshape(-1, self.dim)
            x = x + self._linear(h, layer + "self_attn.out_proj")
            h = self._norm(x, layer + "final_layer_norm")
            x = x + self._linear(nn.gelu(self._linear(h, layer + "fc1")), layer + "fc2")
        h = self._norm(x, "ln_post")
        return self._linear(nn.gelu(self._linear(h, "projector.linear_1")), "projector.linear_2")
