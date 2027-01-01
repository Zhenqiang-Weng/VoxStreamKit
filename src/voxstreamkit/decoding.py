"""Tensor-independent token layout and autoregressive decoding."""

from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from .beam import LocalReview, Review
from .encoder import EncoderCache
from .fusion import FusionStats, PosteriorFusion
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
class AudioRequest:
    """One encoder window. Its cache may be shared only across updates of this stream."""

    pcm: np.ndarray
    cache: EncoderCache | None

    def run(self, model):
        if self.cache is None:
            return model.encode_audio(self.pcm)
        return model.encode_incremental(self.pcm, self.cache)


@dataclass(frozen=True)
class LMRequest:
    """Exactly one forward pass. KV belongs to the requesting stream."""

    cache: Any
    head: Ids
    audio: Any
    text: Ids
    draft: Ids = ()
    top_k: int = 0
    preview: "TextKV | None" = None
    probe: Any | None = None

    def run(self, model):
        if self.preview is not None or self.probe is not None:
            return model.forward_batch([self])[0]
        args = self.cache, self.head, self.audio, self.text
        kwargs = {"top_k": self.top_k} if self.top_k else {}
        if self.draft:
            return model.verify_draft(*args, self.draft, **kwargs)
        return model.forward(*args, **kwargs)

    @property
    def predictions(self):
        return len(self.draft) + 1


def run_steps(model, steps):
    """Synchronous driver for the public Python API and command line."""
    try:
        op = next(steps)
        while True:
            try:
                value = op.run(model)
            except Exception as exc:
                op = steps.throw(exc)
            else:
                op = steps.send(value)
    except StopIteration as done:
        return done.value


def batch_predictions(requests, scores, argmax, top_rows):
    """Split projected rows back into individual next-token or verification results."""
    k = max(r.top_k for r in requests)
    if k:
        ranked = top_rows(scores, k)
    if any(not r.top_k for r in requests):
        choices = argmax(scores)
    out = []
    start = 0
    for request in requests:
        stop = start + request.predictions
        if request.top_k:
            rows = tuple(row[: request.top_k] for row in ranked[start:stop])
        else:
            rows = tuple(choices[start:stop])
        out.append(rows if request.draft else rows[0])
        start = stop
    return out


@dataclass(frozen=True)
class TextKV:
    start: int
    ids: Ids
    layers: list[tuple[Any, Any]]

    def reusable(self, prefix: Ids, refresh: int) -> int:
        n = min(len(self.ids), max(0, len(prefix) - refresh))
        return n if prefix[:n] == self.ids[:n] else 0


@dataclass(frozen=True)
class _PreparedAudio:
    """Independent prefix for the next prompt, with its source window identities."""

    cache: Any
    windows: tuple[list[Any], ...]
    tokens: int

    def matches(self, windows):
        return len(self.windows) <= len(windows) and all(
            old is new for old, new in zip(self.windows, windows, strict=False)
        )


class IncrementalBackend(Backend, Protocol):
    def verify_draft(
        self, cache: Any, head: Ids, audio: Any, text: Ids, draft: Ids, *, top_k: int = 0
    ) -> Ids | tuple[LogProbs, ...]:
        """Predict each proposed token plus one continuation under the current audio."""
        ...

    def branch_next(
        self, cache: Any, offset: int, paths: list[Ids], width: int
    ) -> tuple[LogProbs, ...]: ...
    def branch_score(
        self, cache: Any, offset: int, paths: list[Ids], anchor: Ids
    ) -> list[float]: ...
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
    draft_tokens: int = 0
    accepted_tokens: int = 0
    extra_rollback: int = 0
    beam_searched: bool = False
    beam_changed: bool = False
    beam_ms: float = 0.0
    fusion: FusionStats | None = None
    retry_tokens: int = 0
    retry_accepted: int = 0


def _matched_draft(draft, predictions, eos, *, ranked=False):
    if len(predictions) != len(draft) + 1:
        raise RuntimeError("Invalid draft verification length")
    for i, proposal in enumerate(draft):
        predicted = predictions[i][0][0] if ranked else predictions[i]
        if predicted in eos or proposal != predicted:
            return i
    return len(draft)


def _resume_draft(remaining, token, budget):
    # A local substitution, insertion or deletion may leave the rest of the
    # old suffix intact. Only use a match as a proposal for a fresh forward.
    for i, old in enumerate(remaining[:3]):
        if old == token:
            tail = remaining[i + 1 : i + 1 + budget]
            return tail if len(tail) >= 2 else ()
    return ()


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
        fusion: PosteriorFusion | None = None,
        preview_cache: bool = False,
    ):
        self.backend = backend
        self.cache = backend.new_cache()
        self.cached_audio = 0
        seed = getattr(backend, "seed_prompt", None)
        self.has_head = bool(seed and seed(self.cache))
        self.encoder = EncoderCache(encoder_cache)
        self.text_kv = text_kv
        self.text_refresh = text_refresh
        self.past: TextKV | None = None
        self.preview_cache = preview_cache
        self.preview_prefix: TextKV | None = None
        self.probe = None
        self.approximate = False
        self.profile = profile
        self.scorer = scorer
        self.fusion = fusion
        self.preview = None
        self.history: deque[list[Any]] = deque(maxlen=keep_windows)
        self.parts: list[Any] = []
        self.evicted = 0
        self._prepared: _PreparedAudio | None = None
        self._prepared_windows = 0
        self._spare = None
        if keep_windows and not hasattr(backend, "join_audio"):
            raise ValueError("This backend does not support retaining projected audio")
        if encoder_cache == "block" and not hasattr(backend, "encode_incremental"):
            raise ValueError("This backend does not support block attention")
        if text_kv == "shift" and not hasattr(backend, "shifted_prefill"):
            raise ValueError("This backend does not support shifted text KV")

    def prepare_overlap(self, count: int) -> int:
        """Append newly sealed windows to a fresh causal prefix on the model worker."""
        if not 0 < count <= len(self.history):
            raise ValueError("Invalid number of sealed windows")
        windows = tuple(self.history)[-count:]
        staged = self._prepared
        if staged and not staged.matches(windows):
            staged = None
        done = len(staged.windows) if staged else 0
        if done == count:
            return 0
        # A failed speculative append must never leave a partially written cache live.
        self._prepared = None
        if staged:
            cache = staged.cache
        elif hasattr(self.cache, "stage_overlap"):
            cache = self.cache.stage_overlap()
        elif self._spare is not None:
            cache, self._spare = self._spare, None
        else:
            cache = self.backend.new_cache()
        head = () if staged else self.backend.prompt.before_audio
        parts = [x for w in windows[done:] for x in w]
        audio = parts[0] if len(parts) == 1 else self.backend.join_audio(parts)
        self.backend.prefill_audio_kv(cache, head, audio)
        tokens = (staged.tokens if staged else 0) + len(audio)
        self._prepared = _PreparedAudio(cache, windows, tokens)
        return len(audio)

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
        if self.fusion:
            self.fusion.reset()
        self.evicted = self.cached_audio - keep
        staged, self._prepared = self._prepared, None
        if staged and not staged.matches(self.history):
            staged = None
        self._prepared_windows = len(staged.windows) if staged else 0
        self.cached_audio = staged.tokens if staged else 0
        self.has_head = staged is not None
        self.past = None
        self.preview_prefix = None
        self.probe = None
        self.approximate = False
        if hasattr(self.cache, "rollover"):
            self.cache = self.cache.rollover(staged.cache if staged else None)
            return
        # Swap stream-local slots only after alignment has read the old KV.
        # A recycled slot is logically empty, including its prompt and RoPE offset.
        recycle = getattr(self.backend, "recycle_cache", None)
        empty = recycle(self.cache) if recycle is not None else None
        if staged:
            self.cache, self._spare = staged.cache, empty
        else:
            self.cache = empty if empty is not None else self.backend.new_cache()

    def step(
        self,
        pcm: np.ndarray,
        prefix: Ids,
        limit: int,
        *,
        seal: bool,
        draft: Ids = (),
        review: LocalReview | None = None,
        commit_rollback: int | None = None,
    ) -> Step:
        return run_steps(
            self.backend,
            self.steps(
                pcm,
                prefix,
                limit,
                seal=seal,
                draft=draft,
                review=review,
                commit_rollback=commit_rollback,
            ),
        )

    def steps(
        self,
        pcm,
        prefix,
        limit,
        *,
        seal,
        draft=(),
        review=None,
        commit_rollback=None,
        capture_alignment=False,
    ):
        """Append a new audio block, or replace the as-yet unsealed final block."""
        backend, prompt = self.backend, self.backend.prompt
        state = self.encoder
        start = perf_counter()
        block = state.begin(pcm, seal)
        if self.preview_cache:
            state.preview(commit_rollback is not None)
            if not state.kv_hits and self.has_head:
                backend.crop(self.cache, len(prompt.before_audio) + self.cached_audio)
        # Single-shot windows have nothing to reuse. Keep the native reference path.
        incremental = state.mode == "block" or (
            state.mode == "exact" and (not seal or state.blocks is not None)
        )
        cache = state if incremental and hasattr(backend, "encode_incremental") else None
        request = AudioRequest(block, cache)
        if state.mode != "block" and hasattr(backend, "encode_batch"):
            audio = yield request
        else:
            audio = request.run(backend)
        if self.profile:
            if hasattr(backend, "sync_audio"):
                backend.sync_audio(audio)
            encoded_at = perf_counter()

        n_audio = audio.shape[0]
        old = self.cached_audio + (state.kv_hits if self.preview_cache else 0)
        replayed = 0
        evicted = self.evicted
        if evicted:
            retained = [
                x for window in tuple(self.history)[self._prepared_windows :] for x in window
            ]
            replayed = sum(x.shape[0] for x in retained)
            combined = backend.join_audio([*retained, audio]) if retained else audio
            self._prepared_windows = 0
            self.evicted = 0
        else:
            combined = audio
        text_start = len(prompt.before_audio) + old + replayed + n_audio + len(prompt.after_audio)
        if text_start + len(prefix) + limit > prompt.context_size:
            raise ValueError("Model context exhausted. Reduce segment length or prompt size.")

        reuse = self.past.reusable(prefix, self.text_refresh) if self.past else 0
        kwargs = {"top_k": self.scorer.top_k} if self.scorer else {}
        rows: list[LogProbs] = []
        collect = self.fusion is not None or review is not None
        if self.fusion:
            kwargs = {"top_k": self.fusion.top_k}
        elif review:
            kwargs = {"top_k": max(2, review.width)}
        # Leave room for the mismatch or one more token after a fully accepted draft.
        draft = draft[: limit - 1] if not self.scorer and self.text_kv == "replay" else ()
        if draft and not hasattr(backend, "verify_draft"):
            draft = ()
        accepted = 0
        if reuse:
            # Experimental: changed audio affects higher layers even after RoPE correction.
            token = backend.shifted_prefill(
                self.cache, audio, self.past, reuse, prefix[reuse:], **kwargs
            )
        else:
            head = () if self.has_head else prompt.before_audio
            # A preview may read an older text prefix, but never becomes the source
            # of a new snapshot. Confirmations and final results replay every token.
            preview = self.preview_prefix if commit_rollback is None and not seal else None
            if preview and prefix[: len(preview.ids)] != preview.ids:
                preview = None
            self.approximate = preview is not None or (self.preview_cache and bool(state.kv_hits))
            skipped = len(preview.ids) if preview else 0
            text = prompt.after_audio + prefix[skipped:]
            if capture_alignment and preview is None and hasattr(backend, "new_alignment_probe"):
                self.probe = backend.new_alignment_probe(prefix + draft)
            request = LMRequest(
                self.cache, head, combined, text, draft, preview=preview, probe=self.probe, **kwargs
            )
            if draft:
                predictions = yield request
                accepted = _matched_draft(draft, predictions, prompt.eos, ranked=collect)
                if collect:
                    rows.extend(predictions[:accepted])
                if accepted < len(draft):
                    # Later rows attended to an incorrect proposal. Discard their KV
                    # before continuing with the first new token or stopping at EOS.
                    backend.crop(self.cache, text_start + len(prefix) + accepted)
                token = predictions[accepted]
            else:
                token = yield request
            reuse = skipped
        if self.profile:
            prefilled_at = perf_counter()
        retry, matched = (), 0
        if self.scorer:
            self.preview = None if state.commit else audio
            generated = self.scorer.generate(prefix, token, limit, self._advance)
        else:
            generated = list(draft[:accepted])
            retry_limit = getattr(backend, "continuation_draft_limit", 0) if not collect else 0
            remaining = draft[accepted:] if retry_limit else ()
            while True:
                if collect:
                    rows.append(token)
                    token = token[0][0]
                if token in prompt.eos:
                    break
                generated.append(token)
                if len(generated) == limit:
                    break
                if remaining and 2 <= len(generated) - accepted <= 3:
                    # Keep space for the prediction following the verified rows.
                    budget = min(retry_limit, limit - len(generated) - 1)
                    retry = _resume_draft(remaining, token, budget)
                    if retry:
                        predictions = yield LMRequest(self.cache, (), None, (token,), retry)
                        matched = _matched_draft(retry, predictions, prompt.eos)
                        generated.extend(retry[:matched])
                        if matched < len(retry):
                            backend.crop(self.cache, text_start + len(prefix) + len(generated))
                        token = predictions[matched]
                        remaining = ()
                        continue
                token = yield LMRequest(self.cache, (), None, (token,), **kwargs)

        # A capped final prediction has no corresponding KV entry yet.
        limited = len(generated) == limit
        result = Review(tuple(generated))
        if review and not limited:
            result = review.apply(
                backend, self.cache, text_start + len(prefix), result.tokens, rows
            )
        tokens = result.tokens
        fusion_stats = None
        if self.fusion:
            # The caller sets the cadence. Any optional delay is computed on raw
            # scores above, before the rescoring decision can influence it.
            ready = 0
            if commit_rollback is not None and not limited:
                ready = max(0, len(tokens) - commit_rollback - result.extra_rollback)
            tokens, fusion_stats = self.fusion.update(
                backend, self.cache, text_start + len(prefix), prefix, tokens, rows, ready
            )
        self.past = None
        if self.text_kv == "shift" and not limited:
            ids = prefix + tuple(generated)
            if len(ids) > self.text_refresh:
                self.past = backend.snapshot(self.cache, text_start, ids)
        if self.preview_cache and commit_rollback is not None:
            self.preview_prefix = None
            if not limited and commit_rollback:
                ids = prefix + tokens
                keep = len(ids) - commit_rollback - self.text_refresh
                if keep > 0:
                    self.preview_prefix = backend.snapshot(self.cache, text_start, ids[:keep])

        self.has_head = True
        self.cached_audio += replayed
        if state.commit:
            self.cached_audio += n_audio
            if self.history.maxlen:
                self.parts.append(audio)
                if seal:
                    self.history.append(self.parts)
                    self.parts = []
        # Confirmed but unsealed audio is available only to this second's previews.
        # It is removed before the next bidirectional pass through the full window.
        retained = 0
        if self.preview_cache:
            retained = n_audio if state.capture else state.kv_hits
        backend.crop(self.cache, len(prompt.before_audio) + self.cached_audio + retained)
        if seal:
            self.encoder = EncoderCache(state.mode)
        return Step(
            tokens,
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
            len(draft),
            accepted,
            result.extra_rollback,
            result.searched,
            result.changed,
            result.search_ms,
            fusion_stats,
            len(retry),
            matched,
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
