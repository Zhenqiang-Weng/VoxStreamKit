"""Causal, pause-delimited voice matching for a single 16 kHz stream."""

import asyncio
import logging
import secrets
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .backends.moss_reference import codec_input, encode_prompt

_LOG = logging.getLogger(__name__)
_RATE = 16000
_FRAME = 320  # 20 ms
_PAUSE = 30
_PROMPT = 120
_MAX_VOICES = 8


class SpeakerEncoder:
    """80-bin Kaldi filter banks and per-utterance mean subtraction."""

    def __init__(self, session):
        self.session = session
        (spec,) = session.get_inputs()
        meta = session.get_modelmeta().custom_metadata_map
        if (
            len(spec.shape) != 3
            or spec.shape[-1] != 80
            or meta.get("sample_rate") != "16000"
            or meta.get("feature_normalize_type") != "global-mean"
        ):
            raise ValueError("Expected 16 kHz speaker ONNX with 80-bin mean-normalized input")
        self.name = spec.name
        self.scale = 1 if meta.get("normalize_samples") == "1" else 32768
        self.window = (np.hanning(400) ** 0.85).astype(np.float32)
        edges = np.linspace(np.log1p(20 / 700), np.log1p(8000 / 700), 82)
        frequencies = np.log1p(np.fft.rfftfreq(512, 1 / _RATE) / 700)
        delta = np.abs(frequencies[:, None] - edges[None, 1:-1])
        self.banks = np.maximum(0, 1 - delta / (edges[1] - edges[0])).astype(np.float32)

    def features(self, samples):
        frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
        signal = frames.astype(np.float32) * self.scale
        signal -= signal.mean(axis=1, keepdims=True)
        signal[:, 1:] -= 0.97 * signal[:, :-1]
        signal[:, 0] *= 0.03
        power = np.abs(np.fft.rfft(signal * self.window, 512)) ** 2
        features = np.log(
            np.maximum(power.astype(np.float32) @ self.banks, np.finfo(np.float32).eps)
        )
        return features - features.mean(axis=0)

    def __call__(self, samples):
        vector = self.session.run(None, {self.name: self.features(samples)[None]})[0][0]
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid speaker embedding")
        return vector / norm


@dataclass(eq=False)
class LiveVoice:
    codes: np.ndarray


class VoiceBank:
    """Keep speech prompts private to random handles, never to public preset names."""

    def __init__(self, model, root, capacity):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.enable_cpu_mem_arena = False

        def load(path):
            return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        self.embed = SpeakerEncoder(load(Path(model).expanduser()))
        codec = Path(root).expanduser() / "MOSS-Audio-Tokenizer-Nano-ONNX"
        self.encoder = load(codec / "moss_audio_tokenizer_encode.onnx")
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="voice-prompt")
        self.prompts = {}
        self.draining = OrderedDict()
        self.capacity = capacity * _MAX_VOICES
        self.on_forget = None

    def release(self, token, drain):
        # An ASR socket can finish while its last translation is still running.
        # Evict only completed streams when many short sessions arrive together.
        if drain:
            if len(self.draining) >= self.capacity:
                self.release(next(iter(self.draining)), False)
            self.draining[token] = asyncio.get_running_loop().call_later(
                60, self.release, token, False
            )
            return
        timer = self.draining.pop(token, None)
        if timer:
            timer.cancel()
        voice = self.prompts.pop(token, None)
        if voice is not None and self.on_forget:
            self.on_forget(voice)

    def extract(self, samples, known):
        start = perf_counter()
        vector = self.embed(samples)
        scores = [float(np.dot(vector, past)) for past in known]
        best = int(np.argmax(scores)) if scores and max(scores) >= 0.55 else None
        voice = None
        if best is None and len(known) < _MAX_VOICES:
            audio = codec_input(samples[None], _RATE)
            voice = LiveVoice(encode_prompt(self.encoder, audio))
        return vector, best, voice, round(1000 * (perf_counter() - start), 2)

    def close(self):
        for timer in self.draining.values():
            timer.cancel()
        self.draining.clear()
        self.on_forget = None
        self.pool.shutdown(cancel_futures=True)
        self.prompts.clear()


class VoiceStream:
    """The model only sees samples already delivered to this ASR session."""

    def __init__(self, bank):
        self.bank = bank
        self.profiles = []
        self.buffer = np.empty(0, np.int16)
        self.samples = 0
        self.silence = _PAUSE
        self.collecting = False
        self.audio = []
        self.pending = None
        self.turn = None
        self.change = None
        self.text_end = 0
        self.committed = 0

    def feed(self, pcm):
        block = np.concatenate((self.buffer, pcm))
        n = len(block) // _FRAME * _FRAME
        self.buffer = block[n:].copy()
        frames = block[:n].reshape(-1, _FRAME)
        powers = np.mean(frames.astype(np.float32) ** 2, axis=1)
        for frame, power in zip(frames, powers, strict=True):
            if power < (0.002 * 32768) ** 2:
                self.silence += 1
                if self.silence == _PAUSE:
                    self.collecting = False
                    self.audio.clear()
            else:
                if self.silence >= _PAUSE:
                    self.turn = dict(
                        start_ms=self.samples // 16,
                        source_start=self.text_end if self.turn is not None else 0,
                    )
                    self.collecting = True
                    self.change = dict(self.turn, index=0)
                    self.audio.clear()
                self.silence = 0
            self.samples += _FRAME
            if self.collecting:
                self.audio.append(frame.copy())
                if len(self.audio) > _PROMPT:
                    self.audio.pop(0)
                if len(self.audio) == _PROMPT and self.pending is None:
                    samples = np.concatenate(self.audio).astype(np.float32) / 32768
                    known = [v for v, _ in self.profiles]
                    self.pending = asyncio.get_running_loop().run_in_executor(
                        self.bank.pool, self.bank.extract, samples, known
                    )
                    self.pending.add_done_callback(self._complete)
                    self.pending_turn = self.turn
                    self.collecting = False
                    self.audio.clear()

    def _complete(self, task):
        if task.cancelled():
            return
        self.pending = None
        try:
            vector, index, voice, elapsed = task.result()
        except Exception:
            _LOG.exception("Speaker extraction failed, retaining language presets")
            return
        if self.pending_turn is not self.turn:
            return
        if index is None:
            if voice is None:
                return
            token = secrets.token_urlsafe(24)
            index = len(self.profiles)
            self.profiles.append((vector, token))
            self.bank.prompts[token] = voice
        token = self.profiles[index][1]
        self.change = dict(self.turn, index=index + 1, voice=token, compute_ms=elapsed)

    def annotate(self, message):
        if "text" in message:
            self.text_end = self.committed + len(message["text"].encode("utf-16-le")) // 2
            if message["final"]:
                self.committed = self.text_end
        if self.change:
            message["speaker"] = self.change
            self.change = None

    def close(self, drain=False):
        self.turn = None
        if self.pending:
            self.pending.cancel()
        for _, token in self.profiles:
            self.bank.release(token, drain)
        self.profiles.clear()
        self.audio.clear()
