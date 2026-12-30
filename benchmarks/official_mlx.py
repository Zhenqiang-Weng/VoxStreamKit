"""Reproduce QwenLM/Qwen3-ASR's cumulative streaming policy on our MLX backend.

See qwen_asr/inference/qwen3_asr.py (Git blob d99b91512a5bbc1c15897d97752cfd86ea68d46e).
This compares request construction and rollback, not vLLM's implementation or speed.
"""

import re
from dataclasses import replace
from time import perf_counter

import numpy as np

from qwen_asr_streamkit.stream import SAMPLE_RATE, Event, Stats


def displayed(raw):
    """Forced-language postprocessing. Keep raw text intact for the next prefix."""
    text = re.sub(r"(.)\1{20,}", r"\1", raw.strip(), flags=re.DOTALL)
    # Qwen scans for repeated patterns while there are >=40 characters remaining.
    return re.sub(r"(?=.{40})(.{1,20}?)\1{19,}", r"\1", text, flags=re.DOTALL)


class CumulativeStream:
    """One Mandarin session, with a new full-audio prefill on every decode."""

    def __init__(self, backend, chunk_ms=2000, unfixed=2, rollback_tokens=5, max_new_tokens=32):
        if chunk_ms <= 0 or unfixed < 0 or rollback_tokens < 0 or max_new_tokens < 1:
            raise ValueError("Invalid chunk or decode parameters")
        self.model = backend
        self.size = chunk_ms * SAMPLE_RATE // 1000
        self.unfixed, self.rollback, self.limit = unfixed, rollback_tokens, max_new_tokens
        self.pending = np.empty(0, np.float32)
        self.audio = np.empty(0, np.float32)
        self.count = 0
        self.raw = ""
        self.last = None
        self.closed = False

    def feed(self, samples):
        if self.closed:
            raise RuntimeError("Stream is closed")
        samples = np.asarray(samples)
        if samples.ndim != 1:
            raise ValueError("Expected a mono signal")
        if samples.dtype == np.int16:
            samples = samples.astype(np.float32) / 32768
        elif samples.dtype.kind != "f" or not np.isfinite(samples).all():
            raise ValueError("Expected int16 or finite float audio")
        self.pending = np.concatenate([self.pending, samples.astype(np.float32, copy=False)])
        updates = []
        while len(self.pending) >= self.size:
            block, self.pending = self.pending[: self.size], self.pending[self.size :]
            updates.append(self._generate(block, False))
        return updates

    def _prefix(self, tail):
        if self.count < self.unfixed:
            return ""
        ids = self.model.encode_text(self.raw)
        # Upstream's finish path differs from a whole chunk when the output is short.
        keep = max(int(tail), len(ids) - self.rollback)
        prefix = self.model.decode(ids[:keep])
        while not tail and keep and "\ufffd" in prefix:
            keep -= 1
            prefix = self.model.decode(ids[:keep])
        return prefix

    def _generate(self, block, tail):
        start = perf_counter()
        model, prompt = self.model, self.model.prompt
        self.audio = np.concatenate([self.audio, block])
        prefix = self._prefix(tail)
        prior = model.encode_text(prefix)
        encoded = model.encoder.encode_full(self.audio)
        length = len(prompt.before_audio) + encoded.shape[0] + len(prompt.after_audio) + len(prior)
        if length + self.limit > prompt.context_size:
            raise ValueError("Accumulated input exceeds the checkpoint context")
        # Share only model weights. Each request has its own autoregressive KV.
        cache = model.new_cache()
        token = model.forward(cache, prompt.before_audio, encoded, prompt.after_audio + prior)
        suffix = []
        while token not in prompt.eos:
            suffix.append(token)
            if len(suffix) == self.limit:
                break
            token = model.forward(cache, (), None, (token,))
        self.raw = prefix + model.decode(tuple(suffix))
        self.count += 1
        text = displayed(self.raw)
        stats = Stats(
            cached_audio=0,
            encoded_audio=encoded.shape[0],
            prefix_tokens=len(prior),
            generated_tokens=len(suffix),
            limit_hit=len(suffix) == self.limit,
            compute_ms=round((perf_counter() - start) * 1000, 3),
            cached_mel_frames=0,
            cached_cnn_blocks=0,
            cached_encoder_kv=0,
            cached_text_kv=0,
            encoder_ms=None,
            prefill_ms=None,
            replayed_audio=0,
            evicted_audio=0,
            prior_hits=0,
        )
        # Upstream exposes revisable text, without a public stable_text guarantee.
        self.last = Event(
            0,
            len(self.audio) * 1000 / SAMPLE_RATE,
            text,
            text if tail else "",
            tail,
            stats,
            prior + tuple(suffix),
        )
        return self.last

    def finish(self):
        if self.closed:
            return []
        self.closed = True
        if len(self.pending):
            return [self._generate(self.pending, True)]
        if self.last is None:
            return []
        # A book-keeping event only. The upstream wrapper does not call generate again.
        return [replace(self.last, stable_text=self.last.text, final=True, stats=None)]
