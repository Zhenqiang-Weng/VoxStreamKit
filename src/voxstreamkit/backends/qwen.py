"""Shared Qwen3-ASR chat template and text tokenizer, independent of tensor runtime."""

import json
from pathlib import Path

from tokenizers import Tokenizer

from ..decoding import Ids, Prompt

_LANGUAGES = {"zh": "Chinese", "en": "English", "yue": "Cantonese", "ja": "Japanese"}


class QwenBase:
    def __init__(self, path: Path, language: str, context: str):
        self.config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if self.config["model_type"] != "qwen3_asr" or "text_config" not in self.config:
            raise ValueError("Expected the Transformers-native Qwen3-ASR -hf checkpoint")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        language = _LANGUAGES.get(language.lower(), language.capitalize())
        if not language.isascii() or not language.isalpha() or len(language) < 3:
            raise ValueError("Use zh, en, yue, ja or the full English language name")
        if "<|" in context or "<asr_text>" in context:
            raise ValueError("Context must be plain text without template delimiters")
        # Same single-audio prompt as apply_transcription_request(language=...).
        # Replace its audio_pad with the projected frames, never with token IDs.
        head = f"<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        tail = f"<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage {language}<asr_text>"
        eos = self.config["eos_token_id"]
        self.prompt = Prompt(
            tuple(self.tokenizer.encode(head, add_special_tokens=False).ids),
            tuple(self.tokenizer.encode(tail, add_special_tokens=False).ids),
            frozenset(eos if isinstance(eos, list) else [eos]),
            self.config["text_config"]["max_position_embeddings"],
        )

    def encode_text(self, text: str) -> Ids:
        return tuple(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Ids) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)
