"""Optional local HY-MT worker. Keep MLX state and memory limits separate from ASR."""

import asyncio
import json
import multiprocessing
import os
import signal
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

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


@lru_cache(maxsize=1)
def _load(path):
    # Only imported in the spawned worker, never in the API event loop.
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(64 * 1024**2)
    return load(str(path), tokenizer_config={"trust_remote_code": False})


_cancel_flags = None


def _init_worker(flags):
    global _cancel_flags
    _cancel_flags = flags
    # Let the API process handle Ctrl+C and shut the pool down cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


@lru_cache(maxsize=1)
def _m4_decoder(path):
    from .backends.mlx_translation import M4Translator

    return M4Translator(_load(path)[0])


def _translate(path, source, target, text, slot, m4, draft):
    def cancelled():
        return _cancel_flags is not None and _cancel_flags[slot]

    if cancelled():
        return None
    model, tokenizer = _load(path)
    from mlx_lm import stream_generate

    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": _prompt(source, target, text)}],
        add_generation_prompt=True,
    )
    if m4:
        guesses = tokenizer.encode(draft, add_special_tokens=False) if draft else []
        ids = _m4_decoder(path).generate(tokens, guesses, tokenizer.eos_token_ids, cancelled)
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
        self.flags = flags
        self.free = set(range(len(flags)))

    async def translate(self, text, target, draft="", disconnect=None):
        if not self.free:
            raise BusyError("Translation queue full")
        slot = self.free.pop()
        self.flags[slot] = 0
        try:
            job = asyncio.get_running_loop().run_in_executor(
                self.pool, _translate, self.path, self.source, target, text, slot, self.m4, draft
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
async def translation_service(model_dir, language, capacity, *, m4=False):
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
    pool = ProcessPoolExecutor(
        max_workers=1, mp_context=ctx, initializer=_init_worker, initargs=(flags,)
    )
    try:
        worker = TranslationWorker(pool, path, language, flags, m4)
        # Compile the first decode before accepting live audio.
        if worker.source == "en":
            await worker.translate("Hello.", "zh")
        else:
            await worker.translate("你好。", "en")
        yield worker
    finally:
        await asyncio.to_thread(pool.shutdown, cancel_futures=True)
