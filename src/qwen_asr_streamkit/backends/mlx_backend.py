from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model

from ..decoding import Ids, TextKV
from ..encoder import EncoderCache
from ..rescore import LogProbs
from .mlx_audio import AudioTower
from .qwen import QwenBase


class MLXBackend(QwenBase):
    """Keep the audio encoder in FP16. Optionally quantize the LM in memory."""

    def __init__(self, path: Path, language: str, context: str, bits: int | None):
        super().__init__(path, language, context)
        if bits not in (None, 4, 8):
            raise ValueError("MLX decoder quantization must be 4 or 8 bits")
        args = ModelArgs.from_dict(self.config["text_config"])
        if not args.tie_word_embeddings:
            raise ValueError("This MLX backend expects the tied Qwen3-ASR-0.6B-hf checkpoint")
        # Finish external-disk reads on CPU before submitting conversion kernels.
        # Page faults on slow USB drives can otherwise time out a Metal command.
        with (path / "model.safetensors").open("rb") as source:
            weights = mx.load(source, format="safetensors", stream=mx.cpu)
            mx.eval(weights)
        audio, text = {}, []
        for key, array in weights.items():
            if key.startswith("model.language_model."):
                text.append((key.removeprefix("model.language_model."), array.astype(mx.float16)))
            elif key.startswith("model.audio_tower."):
                audio[key.removeprefix("model.audio_tower.")] = array
            elif key.startswith("model.multi_modal_projector."):
                audio[key.replace("model.multi_modal_projector.", "projector.")] = array
        self.encoder = AudioTower(self.config["audio_config"], audio)
        self.lm = Qwen3Model(args)
        self.lm.load_weights(text, strict=True)
        self.lm.eval()
        if bits:
            nn.quantize(self.lm, group_size=64, bits=bits)
        mx.eval(self.lm.parameters())
        self.name = f"mlx/metal/int{bits}" if bits else "mlx/metal/float16"

    @staticmethod
    def join_audio(parts):
        return mx.concatenate(parts)

    def new_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.lm.layers]

    def encode_audio(self, pcm: np.ndarray) -> mx.array:
        return self.encoder(pcm)

    def encode_incremental(self, pcm: np.ndarray, state: EncoderCache) -> mx.array:
        return self.encoder(pcm, state)

    @staticmethod
    def sync_audio(audio):
        mx.eval(audio)

    def _hidden(self, cache, head, audio, text):
        embeddings = self.lm.embed_tokens(mx.array(head + text, dtype=mx.int32))
        if audio is not None:
            n = len(head)
            embeddings = mx.concatenate([embeddings[:n], audio, embeddings[n:]])
        return self.lm(None, cache=cache, input_embeddings=embeddings[None])

    def audio_attention(self, cache, ids: Ids, audio_tokens: int) -> np.ndarray:
        """Consume the old cache once at rollover. Sample only text prediction rows."""
        head = len(self.prompt.before_audio)
        offset = head + audio_tokens
        if cache[0].offset != offset:
            raise ValueError("Expected an audio-only prefix before the attention probe")
        # The query immediately before a token is the one predicting that token.
        tokens = self.prompt.after_audio + ids[:-1]
        count = min(len(ids), 32)
        end = offset + len(tokens)
        x = self.lm.embed_tokens(mx.array(tokens, dtype=mx.int32))[None]
        mask = create_attention_mask(x, cache[0])
        allowed = mx.arange(end)[None, :] <= mx.arange(end - count, end)[:, None]
        layers = len(self.lm.layers)
        sample = {layers // 2, 2 * layers // 3}
        parts = []
        for i in range(max(sample) + 1):
            layer, c = self.lm.layers[i], cache[i]
            prev = x
            x = layer(x, mask, c)
            if i not in sample:
                continue
            attn = layer.self_attn
            q = attn.q_proj(layer.input_layernorm(prev[:, -count:]))
            q = attn.q_norm(q.reshape(1, count, attn.n_heads, -1)).transpose(0, 2, 1, 3)
            q = attn.rope(q, offset=end - count)
            keys = mx.repeat(c.keys[:, :, :end], attn.n_heads // attn.n_kv_heads, axis=1)
            scores = (q @ keys.swapaxes(-1, -2)).astype(mx.float32) * attn.scale
            prob = mx.softmax(mx.where(allowed, scores, -mx.inf), axis=-1)
            parts.append(prob[0, :, :, head:offset])
        return np.array(mx.concatenate(parts, axis=0))

    def forward(
        self, cache: list[KVCache], head: Ids, audio: mx.array | None, text: Ids, *, top_k=0
    ) -> int | LogProbs:
        hidden = self._hidden(cache, head, audio, text)
        # Project only the last position, even on a long text prefill.
        scores = self.lm.embed_tokens.as_linear(hidden[:, -1])
        if top_k:
            values = scores[0].astype(mx.float32)
            ids = mx.argpartition(-values, top_k - 1)[:top_k]
            logp = values[ids] - mx.logsumexp(values)
            mx.eval(ids, logp)
            return tuple(
                sorted(
                    zip(ids.tolist(), logp.tolist(), strict=True),
                    key=lambda pair: (-pair[1], pair[0]),
                )
            )
        return int(mx.argmax(scores).item())

    def crop(self, cache: list[KVCache], length: int) -> None:
        for layer in cache:
            if layer.offset < length:
                raise RuntimeError("MLX cache is shorter than the audio prefix")
            layer.trim(layer.offset - length)

    @staticmethod
    def snapshot(cache: list[KVCache], start: int, ids: Ids) -> TextKV:
        end = start + len(ids)
        if any(layer.offset != end for layer in cache):
            raise ValueError("Text positions and MLX cache disagree")
        pairs = [
            (mx.contiguous(c.keys[..., start:end, :]), mx.contiguous(c.values[..., start:end, :]))
            for c in cache
        ]
        mx.eval(pairs)
        return TextKV(start, ids, pairs)

    def shift_keys(self, keys: mx.array, delta: int) -> mx.array:
        # Each key receives the SAME delta. Using its original sequence axis
        # here would apply an additional 0..N-1 ramp.
        dim = keys.shape[-1]
        return mx.fast.rope(
            keys.reshape(1, -1, 1, dim),
            dim,
            traditional=False,
            base=self.lm.args.rope_theta,
            scale=1.0,
            offset=delta,
        ).reshape(keys.shape)

    def shifted_prefill(
        self, cache, audio, past: TextKV, reuse: int, suffix: Ids, *, top_k=0
    ) -> int | LogProbs:
        self._hidden(cache, (), audio, self.prompt.after_audio)
        delta = cache[0].offset - past.start
        for layer, (k, v) in zip(cache, past.layers, strict=True):
            layer.update_and_fetch(self.shift_keys(k[..., :reuse, :], delta), v[..., :reuse, :])
        return self.forward(cache, (), None, suffix, top_k=top_k)
