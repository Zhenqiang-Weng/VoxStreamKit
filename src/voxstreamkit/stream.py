"""One stream owns one bounded audio buffer and one decoder KV cache."""

from collections import deque
from dataclasses import dataclass, replace
from math import exp
from time import perf_counter

import numpy as np

from .beam import LocalReview
from .decoding import Backend, Decoder, Ids, run_steps
from .fusion import FusionDecision, FusionStats, PosteriorFusion
from .handoff import Boundaries, Handoff, TextAlignment, align_text, select_suffix
from .numbers_zh import format_numbers
from .rescore import Revision, TailScorer

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class StreamConfig:
    chunk_ms: int = 1000
    window_chunks: int = 1
    rollback_tokens: int = 4
    max_new_tokens: int = 48
    segment_ms: int = 30_000
    overlap_ms: int = 0
    encoder_cache: str = "exact"
    text_kv: str = "replay"
    text_refresh: int = 8
    profile: bool = False
    rescore: bool = False
    hotwords: tuple[str, ...] = ()
    hotword_bonus: float = 1.5
    history_weight: float = 0.25
    top_k: int = 5
    eviction: str = "fixed"
    attention_coverage: float = 0.90
    commit_policy: str = "rollback"
    commit_ms: int | None = None
    draft_tokens: int = 0
    adaptive_rollback: bool = False
    beam_size: int = 1
    fusion_rounds: int = 0
    preview_cache: bool = False
    sentence_guard: bool = False
    zh_numbers: bool = False
    text_alignment: str = "lexical"
    fast_rollover: bool = False
    silence_ms: int = 0
    silence_db: int = -48

    @property
    def review_enabled(self):
        return self.adaptive_rollback or self.beam_size > 1

    def __post_init__(self):
        if self.silence_ms != 0 and not 400 <= self.silence_ms <= 10000:
            raise ValueError("silence_ms must be 0 or 400..10000")
        if not -80 <= self.silence_db <= -20:
            raise ValueError("silence_db must be -80..-20")
        if self.preview_cache and (
            self.commit_policy != "rollback"
            or self.fusion_rounds
            or self.review_enabled
            or self.hotwords
            or self.rescore
            or self.text_kv != "replay"
            or self.encoder_cache != "exact"
            or self.commit_ms is None
            or self.commit_ms <= self.chunk_ms
            or self.chunk_ms < 80
            or self.commit_ms % 1000
            or (self.chunk_ms * self.window_chunks) % self.commit_ms
        ):
            raise ValueError("Preview caching needs aligned confirmations and exact greedy replay")
        if self.fusion_rounds not in (0, 3, 4, 5):
            raise ValueError("fusion_rounds must be 0, 3, 4 or 5")
        if self.fusion_rounds and (
            self.rescore or self.hotwords or self.text_kv != "replay" or self.beam_size > 1
        ):
            raise ValueError("Fusion uses text replay and cannot combine multiple suffix scorers")
        if self.beam_size not in (1, 2, 3, 4):
            raise ValueError("beam_size must be 1, 2, 3 or 4")
        if self.review_enabled and (
            self.text_kv != "replay" or self.rescore or self.hotwords or not self.rollback_tokens
        ):
            raise ValueError("Adaptive rollback needs replay, a mutable tail and no tail scorer")
        if self.draft_tokens < 0:
            raise ValueError("draft_tokens must be nonnegative")
        if self.chunk_ms <= 0 or self.window_chunks < 1 or self.max_new_tokens < 1:
            raise ValueError("chunk_ms, window_chunks and max_new_tokens must be positive")
        if self.encoder_cache not in ("off", "exact", "block"):
            raise ValueError("encoder_cache must be off, exact or block")
        if self.text_kv not in ("replay", "shift") or self.text_refresh < 1:
            raise ValueError("Use replay or shift and refresh at least one text token")
        if self.chunk_ms * self.window_chunks > 8000:
            raise ValueError("The Qwen3-ASR encoder window cannot exceed 8000 ms")
        if not 2 <= self.top_k <= 32 or not 0 <= self.history_weight <= 1:
            raise ValueError("top_k must be 2..32 and history_weight 0..1")
        if not 0 <= self.hotword_bonus <= 5 or isinstance(self.hotwords, str):
            raise ValueError("Use a list of hotwords and a bonus of 0..5")
        if any(not w.strip() or "<|" in w or "<asr_text>" in w for w in self.hotwords):
            raise ValueError("Hotwords must be non-empty plain text")
        if (self.rescore or self.hotwords) and not self.rollback_tokens:
            raise ValueError("Rescoring requires at least one mutable token")
        window = self.chunk_ms * self.window_chunks
        if self.overlap_ms < 0 or self.overlap_ms >= self.segment_ms:
            raise ValueError("overlap_ms must be non-negative and smaller than segment_ms")
        if self.overlap_ms and (self.overlap_ms % window or self.segment_ms % window):
            raise ValueError("Overlap and segment length must align to complete encoder windows")
        if self.eviction not in ("fixed", "attention") or not 0 < self.attention_coverage <= 1:
            raise ValueError("Use fixed or attention eviction and coverage in (0, 1]")
        if self.commit_policy not in ("rollback", "agreement"):
            raise ValueError("Use rollback or agreement text commitment")
        if self.commit_ms is not None and (self.commit_ms <= 0 or self.commit_ms % self.chunk_ms):
            raise ValueError("commit_ms must be a positive multiple of chunk_ms")
        if self.eviction == "attention" and self.overlap_ms < 2 * window:
            raise ValueError("Attention eviction needs an overlap of at least two encoder windows")
        if self.text_alignment not in ("lexical", "attention"):
            raise ValueError("Use lexical or attention for text alignment")
        if self.text_alignment == "attention" and not self.overlap_ms:
            raise ValueError("Attention text alignment requires audio overlap")
        if self.fast_rollover and (not self.overlap_ms or self.eviction != "fixed"):
            raise ValueError("Fast rollover needs fixed audio overlap")
        if self.rollback_tokens < 0 or self.rollback_tokens >= self.max_new_tokens:
            raise ValueError("rollback_tokens must be in [0, max_new_tokens)")
        if self.segment_ms <= 0 or self.segment_ms % self.chunk_ms:
            raise ValueError("segment_ms must be a positive multiple of chunk_ms")


@dataclass(frozen=True)
class Stats:
    cached_audio: int
    encoded_audio: int
    prefix_tokens: int
    generated_tokens: int
    limit_hit: bool
    compute_ms: float
    cached_mel_frames: int
    cached_cnn_blocks: int
    cached_encoder_kv: int
    cached_text_kv: int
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


@dataclass(frozen=True)
class Event:
    """Replace the displayed text for this segment. Only stable_text is immutable."""

    segment: int
    end_ms: float
    text: str
    stable_text: str
    final: bool
    stats: Stats | None
    token_ids: Ids
    context_tokens: int = 0
    revision: Revision | None = None
    handoff: Handoff | None = None
    endpoint: bool = False
    idle: bool = False
    turn_ms: float | None = None


class Stream:
    def __init__(self, backend: Backend, config: StreamConfig = StreamConfig()):
        self.backend = backend
        self.config = config
        if config.preview_cache and not getattr(backend, "supports_preview_cache", False):
            raise ValueError("Preview caching requires MLX")
        if config.fusion_rounds and not hasattr(backend, "branch_score"):
            raise ValueError("This backend does not support candidate fusion")
        if config.beam_size > 1 and not all(
            hasattr(backend, method) for method in ("branch_next", "branch_score")
        ):
            raise ValueError("This backend does not support local beam search")
        if "attention" in (config.eviction, config.text_alignment) and not hasattr(
            backend, "audio_attention"
        ):
            raise ValueError("This backend does not support attention probes")
        self._words = tuple(dict.fromkeys(backend.encode_text(w.strip()) for w in config.hotwords))
        self._chunk = config.chunk_ms * SAMPLE_RATE // 1000
        self._commit = (config.commit_ms or config.chunk_ms) * SAMPLE_RATE // 1000
        self._window = np.empty(self._chunk * config.window_chunks, dtype=np.float32)
        self._capacity = config.segment_ms * SAMPLE_RATE // 1000
        self._overlap = config.overlap_ms * SAMPLE_RATE // 1000
        self._keep = self._overlap // len(self._window)
        self._boundaries = Boundaries(self._keep)
        self._hidden = 0
        self._active = 0
        self._filled = 0
        self._total = 0
        self._turn_start = 0
        self._segment = 0
        self._closed = False
        self._prefix: Ids = ()
        self._decoder: Decoder | None = None
        self._last: Event | None = None
        self._previews: deque[Ids] = deque(maxlen=3)
        self._rollover_draft: Ids = ()
        self._silence = 0
        self._release = config.silence_ms * SAMPLE_RATE // 1000
        self._power = 10 ** (config.silence_db / 10)

    @property
    def rollover_due(self) -> bool:
        return self.config.fast_rollover and self._active == self._capacity

    @property
    def sealed_overlap(self) -> int:
        """Complete windows already available for the next fixed-size overlap."""
        if self._closed or not self.config.fast_rollover:
            return 0
        return max(0, (self._active - (self._capacity - self._overlap)) // self._window.size)

    def prepare_overlap(self) -> int:
        """Optional worker idle work. The synchronous driver can always replay instead."""
        count = self.sealed_overlap
        if not count or self._decoder is None or not hasattr(self.backend, "prefill_audio_kv"):
            return 0
        return self._decoder.prepare_overlap(count)

    @property
    def last_fusion_decision(self) -> FusionDecision | None:
        """Candidate considered on the latest live update, without storing it in trace files."""
        if self._decoder is not None and self._decoder.fusion:
            return self._decoder.fusion.last_decision
        return None

    def tail_probabilities(self) -> dict[int, tuple[tuple[int, float], ...]]:
        """Raw top-k probabilities at current positions. The tail scorer also includes EOS."""
        if self._decoder is not None and self._decoder.fusion:
            return self._decoder.fusion.probabilities()
        if self._decoder is None or self._decoder.scorer is None:
            return {}
        return {
            pos: tuple((c.token, exp(c.logp)) for c in row)
            for pos, row in self._decoder.scorer.rows.items()
        }

    def feed(self, samples: np.ndarray) -> list[Event]:
        """Accept any number of mono 16 kHz float samples or signed int16 samples."""
        return run_steps(self.backend, self.feed_steps(samples))

    def _display(self, event):
        # The prompt, drafts and overlap alignment always use the raw model text.
        if not self.config.zh_numbers:
            return event
        return replace(
            event,
            text=format_numbers(event.text),
            stable_text=format_numbers(event.stable_text, stable=not event.final),
        )

    def feed_steps(self, samples: np.ndarray):
        """Cooperative driver, suspended at encoder and LM forward boundaries."""
        if self._closed:
            raise RuntimeError("Stream is closed")
        samples = np.asarray(samples)
        if samples.ndim != 1:
            raise ValueError("Expected one-dimensional mono audio")
        if samples.dtype == np.int16:
            samples = samples.astype(np.float32) / 32768.0
        elif samples.dtype.kind != "f" or not np.isfinite(samples).all():
            raise ValueError("Expected finite float PCM or signed int16")

        events = []
        while samples.size:
            if self._active == self._capacity:
                try:
                    events.append(self._rollover())
                except Exception:
                    # The optional attention probe consumes the old audio cache.
                    self._closed = True
                    self._decoder = None
                    raise
            count = min(samples.size, self._chunk - self._filled % self._chunk)
            self._window[self._filled : self._filled + count] = samples[:count]
            self._filled += count
            self._total += count
            self._active += count
            samples = samples[count:]
            if self._filled % self._chunk == 0:
                if self._release:
                    block = self._window[self._filled - self._chunk : self._filled]
                    if self._quiet_input(block):
                        events.append(self._idle_event())
                        continue
                final = not self._keep and self._active == self._capacity
                endpoint = bool(self._release and self._silence >= self._release)
                event = yield from self._infer(final=final or endpoint)
                events.append(replace(event, endpoint=True) if endpoint else event)
        return [self._display(event) for event in events]

    def _quiet_input(self, block: np.ndarray) -> bool:
        """Detect a trailing pause on the PCM clock, independent of transport jitter."""
        # Use a lower threshold to release a turn than to start one. A single
        # voiced frame at the end of a chunk cancels the pending release.
        idle = self._decoder is None
        threshold = self._power if idle else self._power * 0.25
        frame = SAMPLE_RATE // 50
        for start in range(0, len(block), frame):
            x = block[start : start + frame]
            if np.dot(x, x) >= threshold * len(x):
                idle = False
                threshold = self._power * 0.25
                self._silence = 0
            else:
                self._silence += len(x)
        return idle

    def _idle_event(self) -> Event:
        # Acknowledge silence without model work or a phantom text segment.
        self._filled = self._active = self._silence = 0
        return Event(
            self._segment,
            self._total * 1000 / SAMPLE_RATE,
            "",
            "",
            False,
            None,
            (),
            idle=True,
            turn_ms=0,
        )

    def finish(self) -> list[Event]:
        """Drain once. Optional rescoring may run a competing suffix even on a full chunk."""
        return run_steps(self.backend, self.finish_steps())

    def finish_steps(self):
        if self._closed:
            return []
        self._closed = True
        if self._release and self._filled and self._decoder is None:
            if self._quiet_input(self._window[: self._filled]):
                return [self._idle_event()]
        if self._filled % self._chunk or (self._decoder and self._decoder.approximate):
            return [self._display((yield from self._infer(final=True)))]
        if self._last is None or self._last.final:
            return []
        ids, revision = self._last.token_ids, None
        if self._decoder.scorer:
            ids, revision = self._decoder.finalize(self._prefix, ids)
        self._decoder = None
        text = self.backend.decode(ids[self._hidden :]).rstrip("\ufffd")
        return [
            self._display(
                replace(
                    self._last,
                    final=True,
                    text=text,
                    stable_text=text,
                    stats=None,
                    token_ids=ids,
                    revision=revision,
                )
            )
        ]

    def _align_context(
        self, keep: int, audio_cut: int, weights: np.ndarray | None
    ) -> TextAlignment:
        last, decoder = self._last, self._decoder
        lexical = self._boundaries.estimate(self._prefix, self.backend.decode, self._hidden, keep)
        ids = last.token_ids
        if len(ids) < 6 or last.stats.limit_hit:
            return TextAlignment(audio_cut, lexical, lexical, "insufficient_evidence")

        # Dynamic audio eviction has already consumed the retiring cache.
        # Otherwise center up to 32 causal rows around the proposed split,
        # staying inside the prefill if it has at least four right anchors.
        cached = False
        if weights is None:
            end = min(lexical + 16, max(lexical + 4, last.stats.prefix_tokens + 1))
            ids = ids[:end]
            if decoder.probe is not None:
                weights = decoder.probe.read(ids, decoder.cached_audio)
                cached = weights is not None
            if weights is None:
                weights = self.backend.audio_attention(decoder.cache, ids, decoder.cached_audio)
        result = align_text(
            weights,
            audio_cut=audio_cut,
            query_end=len(ids),
            lexical_cut=lexical,
            stable=self._prefix,
            hidden=self._hidden,
            decode=self.backend.decode,
        )
        return replace(result, cached=True) if cached else result

    def _rollover(self) -> Event:
        # Only stable words are published. The mutable suffix is decoded again
        # from overlapping audio, including when the next packet is a short tail.
        start = perf_counter()
        keep, mass, reason = self._keep, (), "fixed"
        last = self._last
        decoder = self._decoder
        weights = None
        alignment = None
        if "attention" in (self.config.eviction, self.config.text_alignment):
            sizes = [sum(x.shape[0] for x in window) for window in decoder.history]
            if self.config.eviction == "attention":
                reason = "insufficient_evidence"
                if len(last.token_ids) >= 6 and not last.stats.limit_hit:
                    weights = self.backend.audio_attention(
                        decoder.cache, last.token_ids, decoder.cached_audio
                    )
                    keep, mass, reason = select_suffix(
                        weights, sizes, self.config.attention_coverage
                    )
            if self.config.text_alignment == "attention":
                audio_cut = decoder.cached_audio - sum(sizes[-keep:])
                alignment = self._align_context(keep, audio_cut, weights)
        cut = self._boundaries.trim(
            self._prefix, self.backend.decode, self._hidden, keep, alignment=alignment
        )
        previous = replace(
            last, text=last.stable_text, token_ids=self._prefix, final=True, stats=None
        )
        if self.config.fast_rollover and self.config.draft_tokens and not last.stats.limit_hit:
            # Candidates only. Verify the old mutable tail under the entirely new prompt.
            offset = len(self._prefix)
            self._rollover_draft = last.token_ids[offset : offset + self.config.draft_tokens]
        self._prefix = self._prefix[cut:]
        self._previews.clear()
        self._hidden = len(self._prefix)
        decoder.rollover(keep)
        self._active = keep * self._window.size
        self._segment += 1
        elapsed = round((perf_counter() - start) * 1000, 3)
        return replace(
            previous,
            handoff=Handoff(keep, cut, mass, reason, elapsed, alignment, decoder.cached_audio),
        )

    def _infer(self, *, final: bool):
        start = perf_counter()
        seal = final or self._filled == self._window.size
        prefix = self._prefix
        if self._decoder is None:
            # Start the confirmation clock with the encoder. After 800 ms
            # of idle input an absolute 1 s boundary would cache all seven
            # padded positions at 200 ms, leaving no new query at 400 ms.
            if self._release or self.config.preview_cache:
                self._turn_start = self._total - self._filled
            scorer = None
            if self.config.rescore or self._words:
                scorer = TailScorer(
                    self.backend.prompt.eos,
                    self._words,
                    self.config.hotword_bonus,
                    self.config.history_weight,
                    self.config.top_k,
                    self.config.rollback_tokens,
                )
            self._decoder = Decoder(
                self.backend,
                encoder_cache=self.config.encoder_cache,
                text_kv=self.config.text_kv,
                text_refresh=self.config.text_refresh,
                profile=self.config.profile,
                keep_windows=self._keep,
                scorer=scorer,
                preview_cache=self.config.preview_cache,
                fusion=PosteriorFusion(self.config.fusion_rounds, self.config.top_k)
                if self.config.fusion_rounds
                else None,
            )
        draft, self._rollover_draft = self._rollover_draft, ()
        last = self._last
        if (
            self.config.draft_tokens
            and last is not None
            and last.segment == self._segment
            and not last.final
            and last.token_ids[: len(prefix)] == prefix
        ):
            draft = last.token_ids[len(prefix) : len(prefix) + self.config.draft_tokens]
        review = None
        turn_samples = self._total - self._turn_start
        confirm = final or turn_samples % self._commit == 0
        if self.config.review_enabled and confirm:
            review = LocalReview(
                self.config.beam_size,
                self.config.rollback_tokens,
                tuple(p[len(prefix) :] for p in self._previews if p[: len(prefix)] == prefix),
                final,
            )
        try:
            step = yield from self._decoder.steps(
                self._window[: self._filled],
                prefix,
                self.config.max_new_tokens,
                seal=seal,
                draft=draft,
                review=review,
                commit_rollback=(0 if final else self.config.rollback_tokens) if confirm else None,
                capture_alignment=(
                    not final
                    and self._active == self._capacity
                    and self.config.text_alignment == "attention"
                    and self.config.eviction == "fixed"
                ),
            )
        except Exception:
            # The backend may already have mutated its per-layer caches.
            self._closed = True
            self._decoder = None
            raise
        ids = prefix + step.tokens
        revision = None
        if final and self._decoder.scorer:
            ids, revision = self._decoder.finalize(prefix, ids)
        # A token budget can also stop generation in the middle of a byte sequence.
        text = self.backend.decode(ids[self._hidden :]).rstrip("\ufffd")
        if final:
            cut = len(ids)
        elif not confirm:
            # Preview only. Do not condition the next update on this hypothesis.
            cut = len(prefix)
        else:
            cut = max(len(prefix), len(ids) - self.config.rollback_tokens - step.extra_rollback)
        if not final and self.config.commit_policy == "agreement" and cut > len(prefix):
            # Fast previews can revise even tokens outside the rollback tail.
            # Only commit a prefix supported by two updates in the same segment.
            previous = self._last
            if previous is None or previous.segment != self._segment or previous.final:
                cut = len(prefix)
            else:
                cut = min(cut, len(previous.token_ids))
                for i in range(len(prefix), cut):
                    if ids[i] != previous.token_ids[i]:
                        cut = i
                        break
        held = 0
        if not final and self.config.sentence_guard and cut > len(prefix):
            # A new sentence may initially have too little right context to
            # resolve its opening words. Hold at most two tokens after a stop.
            for count in (1, 2):
                j = cut - count
                if j < max(1, len(prefix)):
                    break
                if self.backend.decode(ids[j - 1 : j]).endswith(("。", "！", "？", "!", "?")):
                    held = count
                    cut = j
                    break
        # A byte-level BPE boundary can bisect a UTF-8 character.
        while cut > len(prefix) and self.backend.decode(ids[:cut]).endswith("\ufffd"):
            cut -= 1
        self._prefix = ids[:cut]
        if self.config.review_enabled:
            if final:
                self._previews.clear()
            else:
                self._previews.append(ids)
        stable = text if final else self.backend.decode(self._prefix[self._hidden :])
        if self._keep and seal and not final:
            self._boundaries.record(self.backend.decode(ids))
        stats = Stats(
            step.cached_audio,
            step.encoded_audio,
            len(prefix),
            len(ids) - len(prefix),
            step.limit_hit,
            round((perf_counter() - start) * 1000, 2),
            step.mel_hits,
            step.cnn_hits,
            step.encoder_kv,
            step.text_kv,
            step.encoder_ms,
            step.prefill_ms,
            step.replayed_audio,
            step.evicted_audio,
            step.prior_hits,
            step.draft_tokens,
            step.accepted_tokens,
            step.extra_rollback + held,
            step.beam_searched,
            step.beam_changed,
            step.beam_ms,
            step.fusion,
            step.retry_tokens,
            step.retry_accepted,
        )
        self._last = Event(
            self._segment,
            self._total * 1000 / SAMPLE_RATE,
            text,
            stable,
            final,
            stats,
            ids,
            self._hidden,
            revision,
            turn_ms=turn_samples * 1000 / SAMPLE_RATE
            if self._release or self._turn_start
            else None,
        )
        if seal:
            self._filled = 0
        if final:
            self._decoder = None
            self._segment += 1
            self._active = 0
            self._prefix = ()
            self._hidden = self._silence = 0
            self._boundaries = Boundaries(self._keep)
            self._rollover_draft = ()
        return self._last
