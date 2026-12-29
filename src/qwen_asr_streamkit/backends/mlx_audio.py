"""Qwen3-ASR's noncausal audio tower for one <=8 second window on Apple Silicon."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from transformers.audio_utils import mel_filter_bank

from ..encoder import EncoderCache, log_mel_frames
from ..stream import SAMPLE_RATE


class AudioTower:
    def __init__(self, config: dict, weights: dict[str, mx.array]):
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

    def _features(self, samples, cache):
        mel = log_mel_frames(samples, self.filters, self.hann, cache)
        if len(mel) > self.limit:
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

    def __call__(self, samples: np.ndarray, cache: EncoderCache | None = None) -> mx.array:
        blocks, valid = self._features(samples, cache)
        x = (
            self._conv(blocks)
            if cache is None
            else cache.convolution(blocks, self._conv, mx.concatenate)
        )
        x = x.reshape(-1, self.dim)[:valid]
        for i in range(self.layers):
            layer = f"layers.{i}."
            h = self._norm(x, layer + "self_attn_layer_norm")
            qkv = self._linear(h, layer + "self_attn.qkv")
            qkv = qkv.reshape(valid, 3, self.heads, -1).transpose(1, 2, 0, 3)
            k, v = qkv[1:2], qkv[2:3]
            if cache is not None:
                k, v = cache.attention(i, k, v, mx.concatenate)
            h = mx.fast.scaled_dot_product_attention(
                qkv[0:1], k, v, scale=(self.dim // self.heads) ** -0.5
            )
            h = h.transpose(0, 2, 1, 3).reshape(valid, self.dim)
            x = x + self._linear(h, layer + "self_attn.out_proj")
            h = self._norm(x, layer + "final_layer_norm")
            x = x + self._linear(nn.gelu(self._linear(h, layer + "fc1")), layer + "fc2")
        h = self._norm(x, "ln_post")
        return self._linear(nn.gelu(self._linear(h, "projector.linear_1")), "projector.linear_2")
