from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model

from ..decoding import Ids, LMRequest, TextKV, batch_predictions
from ..encoder import EncoderCache
from ..rescore import LogProbs
from .mlx_audio import AudioTower
from .qwen import QwenBase


class _WindowKV(KVCache):
    # The usual 24 s prompt fits in one allocation. Longer prompts retain
    # MLX's normal grow-on-demand behaviour, never truncate live context.
    step = 512


def _probe_layers(depth):
    return {depth // 2, 2 * depth // 3}


def _audio_weights(q, keys, scale, head, offset, end):
    """Normalize over the full causal prompt before extracting just its audio columns."""
    allowed = mx.arange(end)[None, :] <= mx.arange(end - q.shape[2], end)[:, None]
    keys = mx.repeat(keys[:, :, :end], q.shape[1] // keys.shape[1], axis=1)
    scores = (q @ keys.swapaxes(-1, -2)).astype(mx.float32) * scale
    prob = mx.softmax(mx.where(allowed, scores, -mx.inf), axis=-1)
    return prob[0, :, :, head:offset]


class _AlignmentProbe:
    """Borrow one stream's rotated prefill rows until its next packet or finish."""

    def __init__(self, prompt, depth, tokens):
        self.prompt = prompt
        self.layers = _probe_layers(depth)
        self.tokens = tokens
        self.parts = []

    def save(self, query, keys, scale):
        count = min(64, len(self.tokens) + 1)
        self.parts.append((mx.contiguous(query[:, :, -count:]), keys, scale))

    def read(self, ids, audio_tokens):
        # Query j predicts token j given ONLY ids[:j]. Draft verification may
        # have rejected a later ID, so never use a row beyond the first mismatch.
        if len(self.parts) != len(self.layers) or self.tokens[: len(ids) - 1] != ids[:-1]:
            return None
        head = len(self.prompt.before_audio)
        offset = head + audio_tokens
        end = offset + len(self.prompt.after_audio) + len(ids) - 1
        skip = len(self.tokens) + 1 - len(ids)
        count = min(len(ids), 32)
        parts = []
        for query, keys, scale in self.parts:
            stop = query.shape[2] - skip
            if stop < count or keys.shape[2] != end + skip:
                return None
            q = query[:, :, stop - count : stop]
            parts.append(_audio_weights(q, keys, scale, head, offset, end))
        return np.array(mx.concatenate(parts, axis=0))


def _top_rows(scores, k):
    values = scores.astype(mx.float32)
    ids = mx.argpartition(-values, k - 1, axis=-1)[:, :k]
    logp = mx.take_along_axis(values, ids, axis=-1) - mx.logsumexp(values, axis=-1, keepdims=True)
    mx.eval(ids, logp)
    return tuple(
        tuple(sorted(zip(tokens, lp, strict=True), key=lambda pair: (-pair[1], pair[0])))
        for tokens, lp in zip(ids.tolist(), logp.tolist(), strict=True)
    )


class _BranchCache(KVCache):
    """One forward from a read-only prefix shared by all paths in the batch."""

    def __init__(self, source, offset):
        super().__init__()
        self.keys, self.values, self.offset = source.keys, source.values, offset

    def update_and_fetch(self, keys, values):
        def append(old, new):
            prefix = old[:, :, : self.offset]
            prefix = mx.broadcast_to(prefix, (new.shape[0], *prefix.shape[1:]))
            return mx.concatenate((prefix, new), axis=2)

        return append(self.keys, keys), append(self.values, values)


class MLXBackend(QwenBase):
    """Load HF weights or a prepared FP16 encoder and INT8 language model."""

    supports_preview_cache = True

    def __init__(
        self,
        path: Path,
        language: str,
        context: str,
        bits: int | None,
        *,
        m4_fusion=False,
        m4_int8_tiles=False,
        m4_compact=False,
        m4_experimental=False,
        m4_ring=False,
        preload=None,
    ):
        start = perf_counter()
        super().__init__(path, language, context)
        if bits not in (None, 4, 8):
            raise ValueError("MLX decoder quantization must be 4 or 8 bits")
        args = ModelArgs.from_dict(self.config["text_config"])
        if not args.tie_word_embeddings:
            raise ValueError("This MLX backend expects the tied Qwen3-ASR-0.6B-hf checkpoint")
        if m4_fusion:
            from .mlx_m4 import M4Fusion, check_device

            check_device(args, bits)
        # Finish external-disk reads on CPU before submitting conversion kernels.
        # Page faults on slow USB drives can otherwise time out a Metal command.
        ready = perf_counter()
        self.prepacked = preload is not None
        packed = None
        if self.prepacked:
            from .mlx_pack import unpack

            weights, read_time = preload.result()
            loaded = perf_counter()
            audio, text, packed = unpack(weights, self.config)
        else:
            with (path / "model.safetensors").open("rb") as source:
                weights = mx.load(source, format="safetensors", stream=mx.cpu)
                mx.eval(weights)
            loaded = perf_counter()
            read_time = loaded - ready
            audio, text = {}, []
            for key, array in weights.items():
                if key.startswith("model.language_model."):
                    text.append(
                        (key.removeprefix("model.language_model."), array.astype(mx.float16))
                    )
                elif key.startswith("model.audio_tower."):
                    audio[key.removeprefix("model.audio_tower.")] = array
                elif key.startswith("model.multi_modal_projector."):
                    audio[key.replace("model.multi_modal_projector.", "projector.")] = array
        self.encoder = AudioTower(
            self.config["audio_config"], audio, prepared=self.prepacked, batch_cnn=m4_compact
        )
        encoded = perf_counter()
        self.lm = Qwen3Model(args)
        if self.prepacked:
            # MLX is lazy. Only construct the module schema, then replace every
            # placeholder before evaluation. No loaded weight is quantized again.
            nn.quantize(self.lm, group_size=64, bits=8)
        self.lm.load_weights(text, strict=True)
        self.lm.eval()
        if bits and not self.prepacked:
            nn.quantize(self.lm, group_size=64, bits=bits)
        mx.eval(self.lm.parameters())
        decoded = perf_counter()
        self.name = f"mlx/metal/int{bits}" if bits else "mlx/metal/float16"
        self.fusion = None
        self.compact = m4_compact
        self.m4_experimental = m4_experimental
        self.m4_ring = m4_ring
        self._prompt_kv = None
        self.ring_tiled = self.ring_wrapped = self.ring_grows = 0
        # One corrected token plus three speculative rows fit the short M4 kernel.
        self.continuation_draft_limit = 3 if (m4_experimental or m4_ring) else 0
        if m4_fusion:
            del weights, audio, text
            self.fusion = M4Fusion(self.lm, packed, tiles=m4_int8_tiles, compact=m4_compact)
            self.name += "+m4-fused"
            if m4_int8_tiles:
                self.name += "+tiles"
            if self.compact:
                self.name += "+compact"
        self.load_times = dict(
            setup=ready - start,
            read=read_time,
            read_wait=loaded - ready,
            encoder=encoded - loaded,
            decoder=decoded - encoded,
            fusion=perf_counter() - decoded,
        )

    @staticmethod
    def join_audio(parts):
        return mx.concatenate(parts)

    def warmup_attention(self):
        if self.m4_ring:
            from .mlx_ring import warmup

            warmup()
            # Only the causal system/user header is independent of the
            # recording. Keep compact KV, never a live ring or its audio.
            head = self.prompt.before_audio
            if self.fusion is not None and 0 < len(head) <= 128:
                cache = self.new_cache()
                self.prefill_audio_kv(cache, head, None)
                self._prompt_kv = self.snapshot(cache, 0, head)
                mx.eval(self._prompt_kv.layers)

    def seed_prompt(self, cache):
        """Initialize an empty stream ring without sharing writable slots."""
        saved = self._prompt_kv
        if saved is None or saved.ids != self.prompt.before_audio or any(c.offset for c in cache):
            return False
        for layer, (keys, values) in zip(cache, saved.layers, strict=True):
            layer.append(keys, values)
        return True

    def new_cache(self) -> list[KVCache]:
        if getattr(self, "m4_ring", False):
            from .mlx_ring import RingCache, RingKV

            return RingCache(RingKV() for _ in self.lm.layers)
        factory = _WindowKV if self.m4_experimental else KVCache
        return [factory() for _ in self.lm.layers]

    def recycle_cache(self, cache):
        """Reset logical lengths for this stream only. Drop oversized buffers."""
        if not self.m4_experimental or any(
            c.keys is None or c.keys.shape[2] > _WindowKV.step for c in cache
        ):
            return None
        self.crop(cache, 0)
        return cache

    def new_alignment_probe(self, tokens):
        return _AlignmentProbe(self.prompt, len(self.lm.layers), tokens)

    def encode_audio(self, pcm: np.ndarray) -> mx.array:
        return self.encoder(pcm)

    def encode_incremental(self, pcm: np.ndarray, state: EncoderCache) -> mx.array:
        return self.encoder(pcm, state)

    def encode_batch(self, requests):
        parts = self.encoder.batch(requests)
        # Start the encoder on Metal while Python builds the decoder graph.
        mx.async_eval(parts)
        return parts

    @staticmethod
    def sync_audio(audio):
        mx.eval(audio)

    def _embeddings(self, head, audio, text):
        embeddings = self.lm.embed_tokens(mx.array(head + text, dtype=mx.int32))
        if audio is not None:
            n = len(head)
            embeddings = mx.concatenate([embeddings[:n], audio, embeddings[n:]])
        return embeddings

    def _hidden(self, cache, head, audio, text):
        return self.lm(
            None, cache=cache, input_embeddings=self._embeddings(head, audio, text)[None]
        )

    def _preview_attention(self, attn, req, index, q, k, v):
        """Insert a rotated text KV span between the new audio prompt and live suffix."""
        cache = req.cache[index]
        past = req.preview
        split = len(req.head) + len(req.audio) + len(self.prompt.after_audio)
        start = cache.offset + split
        front, tail = q[:, :, :split], q[:, :, split:]
        if self.fusion is None:
            end = start + len(past.ids)
            old_k, old_v = past.layers[index]
            old_k = self.shift_keys(old_k, start - past.start)
            left, right = k[:, :, :split], k[:, :, split:]
            front, tail = attn.rope(front, offset=cache.offset), attn.rope(tail, offset=end)
            left, right = attn.rope(left, offset=cache.offset), attn.rope(right, offset=end)
            k = mx.concatenate((left, old_k, right), axis=2)
            v = mx.concatenate((v[:, :, :split], old_v, v[:, :, split:]), axis=2)
        keys, values = cache.update_and_fetch(k, v)
        # Causal attention is right-aligned. The front cannot see any inserted text.
        first = mx.fast.scaled_dot_product_attention(
            front, keys[:, :, :start], values[:, :, :start], scale=attn.scale, mask="causal"
        )
        last = mx.fast.scaled_dot_product_attention(
            tail, keys, values, scale=attn.scale, mask="causal"
        )
        return mx.concatenate((first, last), axis=2)

    def prefill_audio_kv(self, cache, head, audio):
        """Build only the next window's head and acoustic KV. No vocabulary projection."""
        self.forward_batch([LMRequest(cache, head, audio, ())], kv_only=True)

    def _ring_plans(self, requests, kv_spans):
        from .mlx_ring import RingAttention

        plans = []
        for req, span in zip(requests, kv_spans, strict=True):
            front = gap = 0
            if req.preview:
                front = len(req.head) + len(req.audio) + len(self.prompt.after_audio)
                gap = len(req.preview.ids)
            count = span.stop - span.start
            self.ring_grows += req.cache[0].offset + count > req.cache[0].limit
            plan = RingAttention(req.cache, count, front, gap)
            self.ring_tiled += plan.tiled
            self.ring_wrapped += plan.wrapped
            plans.append(plan)
        return plans

    def forward_batch(self, requests, *, kv_only=False):
        """Pack live rows for all linear layers, keeping attention and KV per stream.

        A 1-token continuation can join a long prefill without either padding
        it to the full prefill length or copying every layer's historical KV.
        """
        parts = [self._embeddings(r.head, r.audio, r.text + r.draft) for r in requests]
        ring = self.m4_ring and self.fusion is not None
        masks = (
            None
            if ring
            else [
                create_attention_mask(x[None], r.cache[0])
                for x, r in zip(parts, requests, strict=True)
            ]
        )
        spans = []
        start = 0
        for x in parts:
            spans.append(slice(start, start + len(x)))
            start += len(x)
        single = self.fusion is not None and len(parts) == 1
        x = (parts[0] if single else mx.concatenate(parts))[None]
        total = x.shape[1]
        predictions = sum(r.predictions for r in requests)
        trim_last = not kv_only and self.compact and self.fusion is not None and predictions < total

        def suffix(hidden):
            if single:
                return hidden[:, -predictions:]
            return mx.concatenate(
                [
                    hidden[:, span.stop - r.predictions : span.stop]
                    for r, span in zip(requests, spans, strict=True)
                ],
                axis=1,
            )

        kv_spans = spans
        if self.fusion is not None:
            from .mlx_m4 import Layout

            layout = Layout(requests, spans, len(self.prompt.after_audio))
            kv_spans = layout.kv_spans
        if ring:
            masks = self._ring_plans(requests, kv_spans)
        routes = tuple(zip(requests, spans, kv_spans, masks, strict=True))
        for i, layer in enumerate(self.lm.layers):
            # Every token needs K/V at every layer. Only the prediction rows
            # feed the final norm, so skip earlier queries and MLP rows here.
            last = trim_last and i == len(self.lm.layers) - 1
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            if self.fusion is not None:
                q, k, v = self.fusion.project(i, attn, h, layout)
            else:
                q = attn.q_proj(h).reshape(1, total, attn.n_heads, -1)
                k = attn.k_proj(h).reshape(1, total, attn.n_kv_heads, -1)
                v = attn.v_proj(h).reshape(1, total, attn.n_kv_heads, -1)
                q = attn.q_norm(q).transpose(0, 2, 1, 3)
                k = attn.k_norm(k).transpose(0, 2, 1, 3)
                v = v.transpose(0, 2, 1, 3)
            contexts = []
            for r, span, kv, mask in routes:
                if single:
                    query, keys, values = q, k, v
                else:
                    query, keys, values = q[:, :, span], k[:, :, kv], v[:, :, kv]
                cache = r.cache[i]
                if ring:
                    cache.append(keys, values)
                    if kv_only and i == len(self.lm.layers) - 1:
                        continue
                    if last:
                        query = query[:, :, -r.predictions :]
                    if r.probe is not None and i in r.probe.layers:
                        r.probe.save(query, cache.keys, attn.scale)
                    contexts.append(mask(cache, query, attn.scale, last))
                    continue
                if last:
                    # The fused projection has inserted preview K/V already.
                    # These suffix queries always follow them. MLX's causal
                    # mask aligns the last query with the last key.
                    query = query[:, :, -r.predictions :]
                    mask = "causal" if r.predictions > 1 else None
                elif r.preview:
                    contexts.append(self._preview_attention(attn, r, i, query, keys, values))
                    continue
                if self.fusion is None:
                    query = attn.rope(query, offset=cache.offset)
                    keys = attn.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
                if kv_only and i == len(self.lm.layers) - 1:
                    continue
                if r.probe is not None and i in r.probe.layers:
                    r.probe.save(query, keys, attn.scale)
                contexts.append(
                    mx.fast.scaled_dot_product_attention(
                        query, keys, values, scale=attn.scale, mask=mask
                    )
                )
            if kv_only and i == len(self.lm.layers) - 1:
                stores = [c.storage if ring else c for r in requests for c in r.cache]
                mx.eval([(c.keys, c.values) for c in stores])
                return
            out = contexts[0] if single else mx.concatenate(contexts, axis=2)
            out = out.transpose(0, 2, 1, 3)
            if last:
                x = suffix(x)
            project_out = self.fusion.output[i] if self.fusion else attn.o_proj
            x = x + project_out(out.reshape(1, x.shape[1], -1))
            h = layer.post_attention_layernorm(x)
            x = x + (self.fusion.mlp(i, h) if self.fusion else layer.mlp(h))
            if (self.m4_experimental or ring) and i == 5 and total <= 4 and not kv_only:
                # Start the short M4 vector pass while Python builds the remaining
                # layers. The final prediction still synchronizes the entire graph.
                mx.async_eval(x)
        rows = x[0] if trim_last else suffix(x)[0]
        scores = self.lm.embed_tokens.as_linear(self.lm.norm(rows))
        return batch_predictions(
            requests, scores, lambda s: mx.argmax(s, axis=-1).tolist(), _top_rows
        )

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
        sample = _probe_layers(len(self.lm.layers))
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
            parts.append(_audio_weights(q, c.keys, attn.scale, head, offset, end))
        return np.array(mx.concatenate(parts, axis=0))

    def verify_draft(self, cache, head, audio, text, draft, *, top_k=0):
        if self.fusion is not None:
            return self.forward_batch([LMRequest(cache, head, audio, text, draft, top_k)])[0]
        hidden = self._hidden(cache, head, audio, text + draft)
        # The hidden state just before each proposal predicts it. One batched
        # output projection and host sync replace several autoregressive calls.
        scores = self.lm.embed_tokens.as_linear(hidden[0, -len(draft) - 1 :])
        if top_k:
            return _top_rows(scores, top_k)
        return tuple(mx.argmax(scores, axis=-1).tolist())

    def _branches(self, cache, offset, paths, anchor=()):
        fork = [_BranchCache(c, offset) for c in cache]
        ids = mx.array([p + anchor[:-1] for p in paths], dtype=mx.int32)
        hidden = self.lm(ids, cache=fork)
        return self.lm.embed_tokens.as_linear(hidden[:, -max(1, len(anchor)) :])

    def branch_next(self, cache, offset, paths, width):
        return _top_rows(self._branches(cache, offset, paths)[:, -1], width)

    def branch_score(self, cache, offset, paths, anchor):
        scores = self._branches(cache, offset, paths, anchor).astype(mx.float32)
        ids = mx.broadcast_to(mx.array(anchor)[None, :, None], (*scores.shape[:2], 1))
        lp = mx.take_along_axis(scores, ids, axis=-1)[..., 0] - mx.logsumexp(scores, axis=-1)
        return mx.sum(lp, axis=-1).tolist()

    def forward(
        self, cache: list[KVCache], head: Ids, audio: mx.array | None, text: Ids, *, top_k=0
    ) -> int | LogProbs:
        if self.fusion is not None:
            return self.forward_batch([LMRequest(cache, head, audio, text, top_k=top_k)])[0]
        hidden = self._hidden(cache, head, audio, text)
        # Project only the last position, even on a long text prefill.
        scores = self.lm.embed_tokens.as_linear(hidden[:, -1])
        if top_k:
            return _top_rows(scores, top_k)[0]
        return int(mx.argmax(scores).item())

    def crop(self, cache: list[KVCache], length: int) -> None:
        for layer in cache:
            if layer.offset < length:
                raise RuntimeError("MLX cache is shorter than the audio prefix")
            layer.trim(layer.offset - length)

    @staticmethod
    def snapshot(cache: list[KVCache], start: int, ids: Ids) -> TextKV:
        end = start + len(ids)
        if any(layer.offset < end for layer in cache):
            raise ValueError("Text positions and MLX cache disagree")
        if hasattr(cache, "stage_overlap"):
            pairs = [
                (
                    mx.contiguous(c.read(c.storage.keys, start, end)),
                    mx.contiguous(c.read(c.storage.values, start, end)),
                )
                for c in cache
            ]
        else:
            pairs = [
                (
                    mx.contiguous(c.keys[..., start:end, :]),
                    mx.contiguous(c.values[..., start:end, :]),
                )
                for c in cache
            ]
        mx.async_eval(pairs)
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
