"""One stream owns one bounded audio buffer and one decoder KV cache."""

from dataclasses import dataclass, replace
from math import exp
from time import perf_counter

import numpy as np

from .decoding import Backend, Decoder, Ids
from .handoff import Boundaries, Handoff, select_suffix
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

    def __post_init__(self):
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


class Stream:
    def __init__(self, backend: Backend, config: StreamConfig = StreamConfig()):
        self.backend = backend
        self.config = config
        if config.eviction == "attention" and not hasattr(backend, "audio_attention"):
            raise ValueError("This backend does not support attention eviction")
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
        self._segment = 0
        self._closed = False
        self._prefix: Ids = ()
        self._decoder: Decoder | None = None
        self._last: Event | None = None

    def tail_probabilities(self) -> dict[int, tuple[tuple[int, float], ...]]:
        """Snapshot raw top-k probabilities by current token position, including EOS."""
        if self._decoder is None or self._decoder.scorer is None:
            return {}
        return {
            pos: tuple((c.token, exp(c.logp)) for c in row)
            for pos, row in self._decoder.scorer.rows.items()
        }

    def feed(self, samples: np.ndarray) -> list[Event]:
        """Accept any number of mono 16 kHz float samples or signed int16 samples."""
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
                events.append(self._infer(final=not self._keep and self._active == self._capacity))
        return events

    def finish(self) -> list[Event]:
        """Drain once. Optional rescoring may run a competing suffix even on a full chunk."""
        if self._closed:
            return []
        self._closed = True
        if self._filled % self._chunk:
            return [self._infer(final=True)]
        if self._last is None or self._last.final:
            return []
        ids, revision = self._last.token_ids, None
        if self._decoder.scorer:
            ids, revision = self._decoder.finalize(self._prefix, ids)
        self._decoder = None
        text = self.backend.decode(ids[self._hidden :]).rstrip("\ufffd")
        return [
            replace(
                self._last,
                final=True,
                text=text,
                stable_text=text,
                stats=None,
                token_ids=ids,
                revision=revision,
            )
        ]

    def _rollover(self) -> Event:
        # Only stable words are published. The mutable suffix is decoded again
        # from overlapping audio, including when the next packet is a short tail.
        start = perf_counter()
        keep, mass, reason = self._keep, (), "fixed"
        last = self._last
        decoder = self._decoder
        if self.config.eviction == "attention":
            reason = "insufficient_evidence"
            if len(last.token_ids) >= 6 and not last.stats.limit_hit:
                sizes = [sum(x.shape[0] for x in window) for window in decoder.history]
                weights = self.backend.audio_attention(
                    decoder.cache, last.token_ids, decoder.cached_audio
                )
                keep, mass, reason = select_suffix(weights, sizes, self.config.attention_coverage)
        cut = self._boundaries.trim(self._prefix, self.backend.decode, self._hidden, keep)
        previous = replace(
            last, text=last.stable_text, token_ids=self._prefix, final=True, stats=None
        )
        self._prefix = self._prefix[cut:]
        self._hidden = len(self._prefix)
        decoder.rollover(keep)
        self._active = keep * self._window.size
        self._segment += 1
        elapsed = round((perf_counter() - start) * 1000, 3)
        return replace(previous, handoff=Handoff(keep, cut, mass, reason, elapsed))

    def _infer(self, *, final: bool) -> Event:
        start = perf_counter()
        seal = final or self._filled == self._window.size
        prefix = self._prefix
        if self._decoder is None:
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
            )
        try:
            step = self._decoder.step(
                self._window[: self._filled], prefix, self.config.max_new_tokens, seal=seal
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
        elif self._total % self._commit:
            # Preview only. Do not condition the next update on this hypothesis.
            cut = len(prefix)
        else:
            cut = max(len(prefix), len(ids) - self.config.rollback_tokens)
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
        # A byte-level BPE boundary can bisect a UTF-8 character.
        while cut > len(prefix) and self.backend.decode(ids[:cut]).endswith("\ufffd"):
            cut -= 1
        self._prefix = ids[:cut]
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
        )
        if seal:
            self._filled = 0
        if final:
            self._decoder = None
            self._segment += 1
            self._active = 0
            self._prefix = ()
        return self._last
