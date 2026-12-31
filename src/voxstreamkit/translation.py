"""Optional local HY-MT worker. Keep MLX state and memory limits separate from ASR."""

import asyncio
import json
import multiprocessing
import os
import re
import signal
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter, sleep

from .batching import BusyError

LANGUAGES = {
    "en": ("英语", "English"),
    "zh": ("中文", "Chinese"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
    "fr": ("法语", "French"),
    "de": ("德语", "German"),
    "es": ("西班牙语", "Spanish"),
}


def _source(language):
    name = language.lower()
    if name == "cantonese":
        return "yue"
    return next((code for code, (_, en) in LANGUAGES.items() if name == en.lower()), name)


def _prompt(source, target, text):
    zh, en = LANGUAGES[target]
    if source in ("zh", "yue") or target == "zh":
        return f"将以下文本翻译为{zh}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
    return f"Translate the following segment into {en}, without additional explanation.\n\n{text}"


def _messages(source, target, text, context, speech_budget=None):
    if not context and not speech_budget:
        return _prompt(source, target, text), ""
    zh, en = LANGUAGES[target]
    if speech_budget:
        # A speaking target, never a token limit. A complete thought may run over.
        chars = target in ("zh", "ja", "ko")
        if source in ("zh", "yue") or target == "zh":
            unit = "字" if chars else "词"
            line = "第2行" if context else "译文"
            numbering = "保留编号，" if context else ""
            instruction = (
                f"将以下文本逐行翻译为简洁自然的{zh}，{line}尽量不超过{speech_budget}个{unit}。"
                f"保留原意、数字、术语和否定，省略赘词，{numbering}只输出译文："
            )
        else:
            unit = "characters" if chars else "words"
            part = "line 2" if context else "the translation"
            numbering = "Keep the numbering. " if context else ""
            instruction = (
                f"Translate into concise spoken {en}. Aim for {speech_budget} {unit} in {part}. "
                "Keep facts, names, numbers, terms and negations. Omit fillers. "
                f"{numbering}Output only the translation."
            )
    elif source in ("zh", "yue") or target == "zh":
        instruction = f"将以下文本逐行翻译为简洁自然的{zh}，保留编号，只输出译文，不要额外解释："
    else:
        instruction = (
            f"Translate each line into concise, natural {en}. "
            "Keep the numbering and output only the translation."
        )
    # Give the model a completed first line, but never sample or emit it again.
    current = " ".join(text.splitlines())
    if not context:
        return f"{instruction}\n\n{current}", ""
    previous, translated = context
    return f"{instruction}\n\n1. {previous}\n2. {current}", f"1. {translated}\n2."


def _lost_detail(source, target, text, result):
    """Conservative retry signals, not an estimate of translation quality."""
    numbers = r"\d+(?:[.:/]\d+)*%?"
    if sorted(re.findall(numbers, text)) != sorted(re.findall(numbers, result)):
        return True
    identifiers = re.findall(r"\b[A-Z][A-Z0-9-]+\b", text, re.ASCII)
    if any(term.casefold() not in result.casefold() for term in identifiers):
        return True
    if source in ("zh", "yue") and re.search(r"不是|不能|不可|没有|不要|不得|并不|从未|禁止", text):
        if target == "en":
            return not re.search(
                r"\b(?:no|not|never|without|neither|cannot)\b|n['’]t\b", result, re.I
            )
        if target == "ja":
            return not re.search("ない|なく|ません|ずに|禁止|ぬ[。？]|違う", result)
    return False


@lru_cache(maxsize=1)
def _load(path):
    # Only imported in the spawned worker, never in the API event loop.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(64 * 1024**2)
    return load(str(path), tokenizer_config={"trust_remote_code": False})


_cancel_flags = None
_priority = None


class ASRPriority:
    """Single writer per field. The ASR event loop never waits for the MT process."""

    def __init__(self, ctx):
        self.state = ctx.RawArray("d", 4)

    def notify(self, busy, next_due):
        # Only the ASR scheduler writes these fields.
        self.state[1] = next_due
        self.state[0] = float(busy)

    def checkpoint(self, cancelled, *, prefill=False, partial=False):
        # Don't submit a long prefill immediately before the next live chunk.
        # A saturated ASR server must still let translation advance.
        margin = (0.035 if partial else 0.070) if prefill else 0.012
        max_wait = 0.165 if prefill else 0.105
        start = perf_counter()
        now = start
        while self.state[0] or -0.003 <= self.state[1] - now <= margin:
            if cancelled() or now - start >= max_wait:
                break
            sleep(0.001)
            now = perf_counter()
        if now > start:
            self.state[2] += 1
            self.state[3] += now - start
        return cancelled()

    def metrics(self):
        return {"yields": int(self.state[2]), "wait_ms": round(self.state[3] * 1000, 2)}


def _init_worker(flags, priority):
    global _cancel_flags, _priority
    _cancel_flags = flags
    _priority = priority
    # Let the API process handle Ctrl+C and shut the pool down cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


@lru_cache(maxsize=1)
def _m4_decoder(path):
    from .backends.mlx_translation import M4Translator

    return M4Translator(_load(path)[0])


def _translate(path, source, target, text, slot, m4, draft, context=None, speech_budget=None):
    def cancelled():
        return _cancel_flags is not None and _cancel_flags[slot]

    if cancelled():
        return None
    model, tokenizer = _load(path)
    from mlx_lm import stream_generate

    prompt, prefix = _messages(source, target, text, context, speech_budget)
    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
    )
    if prefix:
        tokens += tokenizer.encode(prefix, add_special_tokens=False)
    if m4:
        guesses = tokenizer.encode(draft, add_special_tokens=False) if draft else []
        decoder = _m4_decoder(path)
        if _priority and _priority.checkpoint(cancelled, prefill=True):
            return None

        def checkpoint():
            return _priority.checkpoint(cancelled) if _priority else cancelled()

        options = {}
        if _priority and (_priority.state[0] or _priority.state[1]):
            options["prefill_checkpoint"] = lambda: _priority.checkpoint(
                cancelled, prefill=True, partial=True
            )
        ids = decoder.generate(tokens, guesses, tokenizer.eos_token_ids, checkpoint, **options)
        if ids is None:
            return None
        result = tokenizer.decode(ids, clean_up_tokenization_spaces=False).strip()
    else:
        pieces = []
        for part in stream_generate(model, tokenizer, tokens, max_tokens=192):
            if cancelled():
                return None
            if part.finish_reason == "length":
                raise RuntimeError("Translation exceeded token budget")
            pieces.append(part.text)
        result = "".join(pieces).strip()
    if speech_budget and (not result or _lost_detail(source, target, text, result)):
        return _translate(path, source, target, text, slot, m4, "", context)
    if context:
        previous, translated = context
        leaked = previous != text and len(translated) >= 12 and result.startswith(translated)
        if not result or leaked or re.search(r"(?:^|\n)\s*[123][.、]\s", result):
            return _translate(path, source, target, text, slot, m4, "")
    if not result:
        raise RuntimeError("Empty translation")
    return result


class TranslationWorker:
    def __init__(self, pool, path, language, flags, m4):
        self.pool = pool
        self.path = path
        self.source = _source(language)
        self.targets = {code: zh for code, (zh, _) in LANGUAGES.items() if code != self.source}
        self.m4 = m4
        self.priority = None
        self.flags = flags
        self.free = set(range(len(flags)))

    async def translate(
        self, text, target, draft="", disconnect=None, *, context=None, speech_budget=None
    ):
        if not self.free:
            raise BusyError("Translation queue full")
        slot = self.free.pop()
        self.flags[slot] = 0
        try:
            job = asyncio.get_running_loop().run_in_executor(
                self.pool,
                _translate,
                self.path,
                self.source,
                target,
                text,
                slot,
                self.m4,
                draft,
                context,
                speech_budget,
            )
        except Exception:
            self.free.add(slot)
            raise
        # Never reuse a flag until its worker has stopped reading it.
        job.add_done_callback(lambda _: self.free.add(slot))
        watcher = asyncio.create_task(disconnect()) if disconnect else None
        try:
            if watcher:
                done, _ = await asyncio.wait((job, watcher), return_when=asyncio.FIRST_COMPLETED)
                if watcher in done and not job.done():
                    self.flags[slot] = 1
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            if not job.done():
                self.flags[slot] = 1
            raise
        finally:
            if watcher:
                watcher.cancel()


@asynccontextmanager
async def translation_service(model_dir, language, capacity, *, m4=False, engine=None):
    if model_dir is None:
        if m4:
            raise ValueError("--m4-translation requires --translation-model")
        yield None
        return
    path = Path(model_dir).expanduser().resolve()
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {path / name}. Specify a local HY-MT MLX model.")
    if json.loads((path / "config.json").read_text())["model_type"] != "hunyuan_v1_dense":
        raise ValueError("--translation-model expects HY-MT1.5-1.8B in MLX format")
    ctx = multiprocessing.get_context("spawn")
    flags = ctx.RawArray("B", capacity)
    priority = ASRPriority(ctx) if m4 and engine is not None else None
    pool = ProcessPoolExecutor(
        max_workers=1, mp_context=ctx, initializer=_init_worker, initargs=(flags, priority)
    )
    try:
        worker = TranslationWorker(pool, path, language, flags, m4)
        worker.priority = priority
        if priority:
            engine.asr_activity = priority.notify
        # Compile the first decode before accepting live audio.
        if worker.source == "en":
            await worker.translate("Hello.", "zh")
        else:
            await worker.translate("你好。", "en")
        yield worker
    finally:
        if priority:
            engine.asr_activity = None
            priority.notify(False, 0)
        await asyncio.to_thread(pool.shutdown, cancel_futures=True)
