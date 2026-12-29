"""Tensor-independent token layout and autoregressive decoding."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from .encoder import EncoderCache
from .rescore import LogProbs, TailScorer

Ids = tuple[int, ...]


@dataclass(frozen=True)
class Prompt:
    before_audio: Ids
    after_audio: Ids
    eos: frozenset[int]
    context_size: int


class Backend(Protocol):
    """One loaded model, shared by streams. All mutable state lives in a cache."""

    name: str
    prompt: Prompt

    def decode(self, ids: Ids) -> str: ...
    def new_cache(self) -> Any: ...
    def encode_audio(self, pcm: np.ndarray) -> Any:
        """Return [audio_tokens, hidden_size] projected embeddings."""
        ...

    def forward(
        self, cache: Any, head: Ids, audio: Any | None, text: Ids, *, top_k: int = 0
    ) -> int | LogProbs:
        """Append positions and return a greedy ID or the requested top-k log probabilities."""
        ...

    def crop(self, cache: Any, length: int) -> None:
        """Retain exactly the first length positions, including the prompt head."""
        ...


@dataclass(frozen=True)
class TextKV:
    start: int
    ids: Ids
    layers: list[tuple[Any, Any]]

    def reusable(self, prefix: Ids, refresh: int) -> int:
        n = min(len(self.ids), max(0, len(prefix) - refresh))
        return n if prefix[:n] == self.ids[:n] else 0


class IncrementalBackend(Backend, Protocol):
    def encode_text(self, text: str) -> Ids: ...
    def encode_incremental(self, pcm: np.ndarray, state: EncoderCache) -> Any: ...
    def sync_audio(self, audio: Any) -> None: ...
    def join_audio(self, parts: list[Any]) -> Any: ...
    def audio_attention(self, cache: Any, ids: Ids, audio_tokens: int) -> np.ndarray: ...
    def snapshot(self, cache: Any, start: int, ids: Ids) -> TextKV: ...
    def shifted_prefill(
        self, cache: Any, audio: Any, past: TextKV, reuse: int, suffix: Ids, *, top_k: int = 0
    ) -> int | LogProbs: ...


@dataclass(frozen=True)
class Step:
    tokens: Ids
    cached_audio: int
    encoded_audio: int
    limit_hit: bool
    mel_hits: int
    cnn_hits: int
    encoder_kv: int
    text_kv: int
    encoder_ms: float | None
    prefill_ms: float | None
    replayed_audio: int
    evicted_audio: int
    prior_hits: int


class Decoder:
    def __init__(
        self,
        backend: Backend,
        *,
        encoder_cache: str = "exact",
        text_kv: str = "replay",
        text_refresh: int = 8,
        profile: bool = False,
        keep_windows: int = 0,
        scorer: TailScorer | None = None,
    ):
        self.backend = backend
        self.cache = backend.new_cache()
        self.cached_audio = 0
        self.has_head = False
        self.encoder = EncoderCache(encoder_cache)
        self.text_kv = text_kv
        self.text_refresh = text_refresh
        self.past: TextKV | None = None
        self.profile = profile
        self.scorer = scorer
        self.preview = None
        self.history: deque[list[Any]] = deque(maxlen=keep_windows)
        self.parts: list[Any] = []
        self.evicted = 0
        if keep_windows and not hasattr(backend, "join_audio"):
            raise ValueError("This backend does not support retaining projected audio")
        if encoder_cache == "block" and not hasattr(backend, "encode_incremental"):
            raise ValueError("This backend does not support block attention")
        if text_kv == "shift" and not hasattr(backend, "shifted_prefill"):
            raise ValueError("This backend does not support shifted text KV")

    def rollover(self, windows: int | None = None) -> None:
        """Retain projected overlap, never stale KV conditioned on discarded audio."""
        if windows is not None:
            if not 0 < windows <= len(self.history):
                raise ValueError("Invalid retention count")
            while len(self.history) > windows:
                self.history.popleft()
        keep = sum(x.shape[0] for window in self.history for x in window)
        if self.parts or not 0 < keep < self.cached_audio:
            raise RuntimeError("Rollover requires a completed window and a smaller overlap")
        if self.scorer:
            self.scorer.reset()
            self.preview = None
        self.evicted = self.cached_audio - keep
        self.cached_audio = 0
        self.has_head = False
        self.past = None
        self.cache = self.backend.new_cache()

    def step(self, pcm: np.ndarray, prefix: Ids, limit: int, *, seal: bool) -> Step:
        """Append a new audio block, or replace the as-yet unsealed final block."""
        backend, prompt = self.backend, self.backend.prompt
        state = self.encoder
        start = perf_counter()
        block = state.begin(pcm, seal)
        # Single-shot windows have nothing to reuse. Keep the native reference path.
        incremental = state.mode == "block" or (
            state.mode == "exact" and (not seal or state.blocks is not None)
        )
        if incremental and hasattr(backend, "encode_incremental"):
            audio = backend.encode_incremental(block, state)
        else:
            audio = backend.encode_audio(block)
        if self.profile:
            if hasattr(backend, "sync_audio"):
                backend.sync_audio(audio)
            encoded_at = perf_counter()

        n_audio = audio.shape[0]
        old = self.cached_audio
        replayed = 0
        evicted = self.evicted
        if evicted:
            retained = [x for window in self.history for x in window]
            replayed = sum(x.shape[0] for x in retained)
            combined = backend.join_audio([*retained, audio])
            self.evicted = 0
        else:
            combined = audio
        text_start = len(prompt.before_audio) + old + replayed + n_audio + len(prompt.after_audio)
        if text_start + len(prefix) + limit > prompt.context_size:
            raise ValueError("Model context exhausted. Reduce segment length or prompt size.")

        reuse = self.past.reusable(prefix, self.text_refresh) if self.past else 0
        kwargs = {"top_k": self.scorer.top_k} if self.scorer else {}
        if reuse:
            # Experimental: changed audio affects higher layers even after RoPE correction.
            token = backend.shifted_prefill(
                self.cache, audio, self.past, reuse, prefix[reuse:], **kwargs
            )
        else:
            head = () if self.has_head else prompt.before_audio
            token = backend.forward(
                self.cache, head, combined, prompt.after_audio + prefix, **kwargs
            )
        if self.profile:
            prefilled_at = perf_counter()
        if self.scorer:
            self.preview = None if state.commit else audio
            generated = self.scorer.generate(prefix, token, limit, self._advance)
        else:
            generated = []
            while token not in prompt.eos:
                generated.append(token)
                if len(generated) == limit:
                    break
                token = backend.forward(self.cache, (), None, (token,))

        # A capped final prediction has no corresponding KV entry yet.
        limited = len(generated) == limit
        self.past = None
        if self.text_kv == "shift" and not limited:
            ids = prefix + tuple(generated)
            if len(ids) > self.text_refresh:
                self.past = backend.snapshot(self.cache, text_start, ids)

        self.has_head = True
        self.cached_audio += replayed
        if state.commit:
            self.cached_audio += n_audio
            if self.history.maxlen:
                self.parts.append(audio)
                if seal:
                    self.history.append(self.parts)
                    self.parts = []
        backend.crop(self.cache, len(prompt.before_audio) + self.cached_audio)
        if seal:
            self.encoder = EncoderCache(state.mode)
        return Step(
            tuple(generated),
            old,
            n_audio,
            limited,
            state.mel_hits,
            state.cnn_hits,
            state.kv_hits,
            reuse,
            round(1000 * (encoded_at - start), 3) if self.profile else None,
            round(1000 * (prefilled_at - encoded_at), 3) if self.profile else None,
            replayed,
            evicted,
            self.scorer.hits if self.scorer else 0,
        )

    def _advance(self, token):
        return self.backend.forward(self.cache, (), None, (token,), top_k=self.scorer.top_k)

    def finalize(self, stable: Ids, ids: Ids):
        """The cache is still cropped at the audio boundary. This consumes it."""

        def restart(other):
            return self.backend.forward(
                self.cache,
                (),
                self.preview,
                self.backend.prompt.after_audio + other,
                top_k=self.scorer.top_k,
            )

        return self.scorer.finalize(stable, ids, restart, self._advance)
