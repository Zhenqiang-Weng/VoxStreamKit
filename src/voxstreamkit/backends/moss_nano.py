"""Local MOSS-TTS-Nano ONNX graphs, fixed sampling and incremental codec decode."""

import json
import re
from pathlib import Path

import numpy as np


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


class MossNano:
    """Share immutable sessions only. Each iterator owns all its mutable state."""

    name = "moss-nano-onnx-cpu"

    def __init__(self, model_dir, threads=1):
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
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(path):
            return ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )

        self.prefill = load(tts / "moss_tts_prefill.onnx")
        self.decode = load(tts / "moss_tts_decode_step.onnx")
        self.sample = load(tts / "moss_tts_local_fixed_sampled_frame.onnx")
        self.codec = load(codec / "moss_audio_tokenizer_decode_step.onnx")
        self.past_names = [x.name for x in self.decode.get_inputs()[2:]]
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

    def _prompt(self, ids, voice):
        c, t = self.config, self.templates
        codes = self.voices[voice]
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
            if endpoint is not None:
                draws[0] = endpoint.assistant_draw(draws[0])
            more, tokens = self.sample.run(
                None,
                {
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
        voice = voice or {"zh": "Junhao", "ja": "Mei"}.get(language, "Ava")
        # Mei can repeat very short questions long past the last syllable.
        # Use a separate, deterministic sampling stream for these utterances.
        short_question = (
            language == "ja" and voice == "Mei" and len(text) <= 8 and text.endswith(("?", "？"))
        )
        rng = np.random.default_rng(2025 if short_question else 1234)
        single = None
        if language == "ja" and voice == "Mei":
            single = re.fullmatch(r"([ぁ-ヿ一-鿿々ー]{1,16})[。.!！?？]", text.strip())
        elif language == "zh" and voice == "Junhao":
            single = re.fullmatch(r"([一-鿿]{1,8})[。.!！?？]", text.strip())
        for ids in _segments(text, self.tokenizer.encode):
            state = self.empty
            endpoint = _ShortEndpoint(single[1], self.sample_rate, language) if single else None
            for frame in self._frames(ids, voice, rng, endpoint):
                audio, length, *next_state = self.codec.run(
                    self.codec_outputs,
                    {
                        **state,
                        "audio_codes": frame.astype(np.int32, copy=False)[None, None],
                        "audio_code_lengths": np.ones(1, np.int32),
                    },
                )
                state = dict(zip(self.state_names, next_state, strict=True))
                if length.item():
                    samples = audio[0, :, : length.item()].T
                    if endpoint is not None:
                        endpoint.observe(samples)
                    yield np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
