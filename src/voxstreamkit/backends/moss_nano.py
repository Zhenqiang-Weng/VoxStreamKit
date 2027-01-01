"""Local MOSS-TTS-Nano ONNX graphs, fixed sampling and incremental codec decode."""

import json
import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Lock

import numpy as np

from ..speakers import LiveVoice


class _ShortEndpoint:
    """Favor a likely EOS only at a quiet release of one short utterance."""

    def __init__(self, body, rate, language):
        # Junhao can start a second utterance after a long pause. Wait for
        # two quiet codec frames before favoring its weaker EOS signal.
        if language == "zh":
            minimum, release, draw = max(0.32, 0.10 * len(body)), 0.16, 0.999
        else:
            minimum, release, draw = max(0.48, 0.075 * len(body)), 0.08, 0.95
        self.minimum = rate * minimum
        self.release = rate * release
        self.draw = draw
        self.voiced = self.quiet = 0

    def observe(self, samples):
        # Count voiced samples, not time since the request. A leading silence
        # or a long internal hesitation must not satisfy the duration guard.
        peak = np.max(np.abs(samples))
        if peak > 0.015:
            self.voiced += len(samples)
        quiet = peak < 0.005 and np.mean(samples * samples) < 0.001**2
        self.quiet = self.quiet + len(samples) if quiet else 0

    def assistant_draw(self, draw):
        # In the fixed ONNX sampler a larger uniform draw favors audio_end.
        # The codec path and all audio codebook draws remain unchanged.
        if self.voiced >= self.minimum and self.quiet >= self.release:
            return max(draw, self.draw)
        return draw


class _LiveEndpoint:
    """A noisy reference may elicit room tone or an extra utterance."""

    def __init__(self, text, rate):
        self.rate = rate
        # Only favor EOS after a plausible amount of speech. Keep pauses inside
        # lists or compound sentences, even if an individual clause is short.
        self.minimum = max(0.72, len(text.split()) * 0.17)
        self.compound = bool(re.search(r"[,;:，、；。！？.!?]", text.rstrip(".!?。！？")))
        self.voiced = self.quiet = 0
        self.releases = []

    def observe(self, samples):
        power = np.mean(samples * samples) if len(samples) else 0.0
        if power > 0.008**2:
            self.voiced += len(samples)
        self.quiet = self.quiet + len(samples) if power < 0.003**2 else 0
        self.releases.append(
            self.voiced >= self.minimum * self.rate
            and self.quiet >= (1.2 if self.compound else 0.48) * self.rate
        )

    def assistant_draw(self, draw, step):
        # Frame step-1 may still be in the codec. Read the same completed
        # observation with or without speculative frame overlap.
        if step >= 2 and self.releases[step - 2]:
            return max(draw, 0.99999)
        return draw


def _segments(text, encode, budget=48):
    """Bound each prefill. Prefer a nearby clause or word boundary."""
    while text:
        ids = encode(text)
        if len(ids) <= budget:
            yield ids
            return
        lo, hi = 1, len(text)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if len(encode(text[:mid])) <= budget:
                lo = mid
            else:
                hi = mid
        choices = range(lo, lo // 2, -1)
        end = next(
            (i for marks in ("。！？.!?；;\n", "，,、 ") for i in choices if text[i - 1] in marks),
            lo,
        )
        yield encode(text[:end].strip())
        text = text[end:].lstrip()


def _session_options(ort, threads, *, low_memory, prefill):
    # Keep options private to one graph. Prepacking is essential on the
    # per-frame decoder, sampler and codec, even in low-memory mode.
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if low_memory:
        options.enable_cpu_mem_arena = False
        if prefill:
            # Prefill and decode read the same external weights. Avoid
            # keeping a second packed copy for the once-per-phrase pass.
            options.add_session_config_entry("session.disable_prepacking", "1")
    return options


def _overlap(frames, worker):
    """Overlap the next model step with codec work. Never queue a second step."""
    frame = next(frames, None)
    while frame is not None:
        upcoming = worker.submit(next, frames, None)
        try:
            yield frame
            frame = upcoming.result()
        finally:
            # A cancelled reader can close while ORT is still using the KV.
            if not upcoming.done() and not upcoming.cancel():
                upcoming.exception()


class MossNano:
    """Share model weights and read-only prompt KV. Each stream owns its generation."""

    name = "moss-nano-onnx-cpu"
    ahead = None
    default_voice = None

    def __init__(
        self, model_dir, threads=1, *, low_memory=False, reference=None, reference_start=0.0
    ):
        import onnxruntime as ort
        import sentencepiece as spm

        root = Path(model_dir).expanduser()
        tts = root / "MOSS-TTS-Nano-100M-ONNX"
        codec = root / "MOSS-Audio-Tokenizer-Nano-ONNX"

        def read(path):
            return json.loads(path.read_text(encoding="utf-8"))

        manifest = read(tts / "browser_poc_manifest.json")
        meta = read(codec / "codec_browser_onnx_meta.json")
        self.sample_rate = int(meta["codec_config"]["sample_rate"])
        self.channels = int(meta["codec_config"]["channels"])
        self.config = manifest["tts_config"]
        self.max_frames = int(manifest["generation_defaults"]["max_new_frames"])
        self.templates = manifest["prompt_templates"]
        self.voices = {
            v["voice"]: np.asarray(v["prompt_audio_codes"], np.int32)
            for v in manifest["builtin_voices"]
        }
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(tts / "tokenizer.model"))
        self.low_memory = low_memory

        def load(path, *, prefill=False):
            options = _session_options(ort, threads, low_memory=low_memory, prefill=prefill)
            return ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )

        self.resident = None
        self.lookup = {}
        if reference is not None:
            from .moss_reference import encode_reference

            self.voices["reference"] = encode_reference(reference, reference_start, codec, load)
            self.default_voice = "reference"
        elif reference_start:
            raise ValueError("--tts-reference-start requires --tts-reference")
        if (tts / "voxstreamkit_global.onnx").is_file():
            from .moss_resident import ResidentDecoder

            if low_memory:
                raise ValueError("Use the original Nano model with --tts-low-memory")
            self.sample = load(tts / "voxstreamkit_local.onnx")
            self.resident = ResidentDecoder(tts, load)
            self.prefixes = OrderedDict()
            self.prefix_lock = Lock()
            self.lookup = self.resident.local
        else:
            self.prefill = load(tts / "moss_tts_prefill.onnx", prefill=True)
            self.decode = load(tts / "moss_tts_decode_step.onnx")
            self.past_names = [x.name for x in self.decode.get_inputs()[2:]]
            self.sample = load(tts / "moss_tts_local_fixed_sampled_frame.onnx")
        self.codec = load(codec / "moss_audio_tokenizer_decode_step.onnx")
        self.state_names = [x.name for x in self.codec.get_inputs()[2:]]
        self.codec_outputs = ["audio", "audio_lengths"] + [
            "_out_".join(name.rsplit("_", 1)) for name in self.state_names
        ]
        # ORT inputs are read-only. Reuse the initial empty caches for each new sentence.
        self.empty = {}
        for spec in meta["streaming_decode"]["transformer_offsets"]:
            self.empty[spec["input_name"]] = np.zeros(spec["shape"], np.int32)
        for spec in meta["streaming_decode"]["attention_caches"]:
            self.empty[spec["offset_input_name"]] = np.zeros(spec["offset_shape"], np.int32)
            self.empty[spec["cached_positions_input_name"]] = np.full(
                spec["positions_shape"], -1, np.int32
            )
            for name in ("cached_keys_input_name", "cached_values_input_name"):
                self.empty[spec[name]] = np.zeros(spec["cache_shape"], np.float32)
        if self.resident:
            self.resident.pin()
            if threads > 1:
                self.ahead = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech-frame")

    def close(self):
        if self.ahead:
            self.ahead.shutdown()
        if self.resident:
            self.prefixes.clear()
            self.resident.close()
        if self.default_voice == "reference":
            self.voices.pop("reference", None)
            self.default_voice = None

    def forget_voice(self, voice):
        if self.resident:
            with self.prefix_lock:
                self.prefixes.pop(voice, None)

    def _prompt(self, ids, voice):
        c, t = self.config, self.templates
        codes = voice.codes if isinstance(voice, LiveVoice) else self.voices[voice]
        prefix = [*t["user_prompt_prefix_token_ids"], c["audio_start_token_id"]]
        suffix = [
            c["audio_end_token_id"],
            *t["user_prompt_after_reference_token_ids"],
            *ids,
            *t["assistant_prompt_prefix_token_ids"],
            c["audio_start_token_id"],
        ]
        size = len(prefix) + len(codes) + len(suffix)
        rows = np.full((1, size, 1 + c["n_vq"]), c["audio_pad_token_id"], np.int32)
        rows[0, : len(prefix), 0] = prefix
        rows[0, -len(suffix) :, 0] = suffix
        ref = rows[0, len(prefix) : -len(suffix)]
        ref[:, 0] = c["audio_user_slot_token_id"]
        ref[:, 1:] = codes
        return rows

    def _frames(self, ids, voice, rng, endpoint=None):
        config = self.config
        rows = self._prompt(ids, voice)
        length = rows.shape[1]
        if self.resident:
            text_start = (
                length - len(ids) - len(self.templates["assistant_prompt_prefix_token_ids"]) - 1
            )
            with self.prefix_lock:
                cache = self.prefixes.setdefault(voice, [])
                self.prefixes.move_to_end(voice)
                if len(self.prefixes) > 3:
                    self.prefixes.popitem(last=False)
                hidden, *kv = self.resident.prefill(rows, text_start, cache)
        else:
            hidden, *kv = self.prefill.run(
                None, {"input_ids": rows, "attention_mask": np.ones((1, length), np.int32)}
            )
        n = config["n_vq"]
        seen = np.zeros((1, n, config["audio_codebook_sizes"][0]), np.int32)
        step = np.empty((1, 1, n + 1), np.int32)
        step[0, 0, 0] = config["audio_assistant_slot_token_id"]
        for i in range(self.max_frames):
            # Sample in the same order and precision as the upstream ONNX fixed graph.
            draws = np.minimum(rng.random(n + 1), 0.99999994).astype(np.float32)
            if isinstance(endpoint, _LiveEndpoint):
                draws[0] = endpoint.assistant_draw(draws[0], i)
            elif endpoint is not None:
                draws[0] = endpoint.assistant_draw(draws[0])
            more, tokens = self.sample.run(
                None,
                {
                    **self.lookup,
                    "global_hidden": hidden[:, -1] if hidden.ndim == 3 else hidden,
                    "repetition_seen_mask": seen,
                    "assistant_random_u": draws[:1],
                    "audio_random_u": draws[None, 1:],
                },
            )
            if not more.item():
                return
            frame = tokens.reshape(n)
            yield frame
            seen[0, np.arange(n), frame] = 1
            step[0, 0, 1:] = frame
            if self.resident:
                hidden, *kv = self.resident.forward(step, kv)
                continue
            hidden, *kv = self.decode.run(
                None,
                {
                    "input_ids": step,
                    "past_valid_lengths": np.array([length + i], np.int32),
                    **dict(zip(self.past_names, kv, strict=True)),
                },
            )
        raise RuntimeError("MOSS-TTS-Nano reached its frame limit")

    def stream(self, text, language, voice=None):
        voice = voice or self.default_voice or {"zh": "Junhao", "ja": "Mei"}.get(language, "Ava")
        if isinstance(voice, LiveVoice) and language == "ja":
            # A single ASR clause can become multiple complete sentences.
            # Give each its own codec state and EOS rather than letting a
            # second sentence force continuation beyond the frame limit.
            sentences = re.split(r"(?<=[。！？])(?=[ぁ-ヿ一-鿿A-Za-z0-9])", text)
            if len(sentences) > 1:
                for sentence in sentences:
                    rng = np.random.default_rng(1234 if len(sentence) <= 16 else 2025)
                    for ids in _segments(sentence, self.tokenizer.encode):
                        yield from self._packets(ids, voice, rng, None)
                return
        # Mei can repeat very short questions long past the last syllable.
        # Use a separate, deterministic sampling stream for these utterances.
        short_question = (
            language == "ja" and voice == "Mei" and len(text) <= 8 and text.endswith(("?", "？"))
        )
        # Long enumerations with a live voice can repeat the preceding list.
        enumeration = isinstance(voice, LiveVoice) and language == "en" and text.count(",") >= 3
        rng = np.random.default_rng(2025 if short_question or enumeration else 1234)
        single = None
        if language == "ja" and voice == "Mei":
            single = re.fullmatch(r"([ぁ-ヿ一-鿿々ー]{1,16})[。.!！?？]", text.strip())
        elif language == "zh" and voice == "Junhao":
            single = re.fullmatch(r"([一-鿿]{1,8})[。.!！?？]", text.strip())
        for ids in _segments(text, self.tokenizer.encode):
            # The word-count release rule does not transfer to Japanese, whose
            # internal pauses can be longer than an English phrase boundary.
            if isinstance(voice, LiveVoice) and language == "en":
                yield from self._live_packets(ids, voice, rng)
                continue
            endpoint = _ShortEndpoint(single[1], self.sample_rate, language) if single else None
            yield from self._packets(ids, voice, rng, endpoint)

    def _live_packets(self, ids, voice, rng):
        text = self.tokenizer.decode(ids)
        for attempt in range(2):
            endpoint = _LiveEndpoint(text, self.sample_rate)
            pending = []
            sent = False
            with closing(self._packets(ids, voice, rng, endpoint)) as packets:
                for packet in packets:
                    if not attempt and not sent and endpoint.quiet:
                        # Only completely quiet leading packets may be retried.
                        # Nothing already sent to the listener can be replaced.
                        pending.append(packet)
                        if endpoint.quiet >= self.sample_rate * 0.32:
                            break
                        continue
                    sent = True
                    yield from pending
                    pending.clear()
                    yield packet
                else:
                    yield from pending
                    return
            rng = np.random.default_rng(2025)

    def _packets(self, ids, voice, rng, endpoint):
        state = self.empty
        frames = self._frames(ids, voice, rng, endpoint)
        if self.ahead and not isinstance(endpoint, _ShortEndpoint):
            frames = _overlap(frames, self.ahead)
        try:
            for frame in frames:
                audio, length, *next_state = self.codec.run(
                    self.codec_outputs,
                    {
                        **state,
                        "audio_codes": frame.astype(np.int32, copy=False)[None, None],
                        "audio_code_lengths": np.ones(1, np.int32),
                    },
                )
                state = dict(zip(self.state_names, next_state, strict=True))
                samples = audio[0, :, : length.item()].T
                if isinstance(endpoint, _LiveEndpoint) or (endpoint and length.item()):
                    endpoint.observe(samples)
                if length.item():
                    yield np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
        finally:
            if hasattr(frames, "close"):
                frames.close()
