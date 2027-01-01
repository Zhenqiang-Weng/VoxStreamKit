"""Optional local HY-MT worker. Keep MLX state and memory limits separate from ASR."""

import asyncio
import json
import multiprocessing
import os
import re
import signal
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter, sleep

from .batching import BusyError
from .translation_facts import (
    has_negation,
    lost_facts,
    repair_span,
    restore_day,
    restore_quantities,
)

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


def _spoken_input(text):
    """Tighten common discourse markers without clipping a clause at a word limit."""
    if re.search(r"[「『“《\"']", text):
        return text
    text = re.sub(r"^(?:简单来说|换句话说|也就是说|大家看一下)[，,](?=.{6})", "", text)
    text = re.sub(r"^(?:那么|那)(?=接下来|我们|现在)", "", text)
    text = re.sub(r"(如果|即便|即使|假如)说(?=[你我他她它这那])", r"\1", text)
    text = re.sub(r"([讲看谈说想试问])一\1", r"\1\1", text)
    text = re.sub(r"(非常|特别|真的)\1", r"\1", text)
    return text


def _spoken_result(target, result, budget):
    """Prefer the shorter equivalent only when the first decode exceeds its target."""
    if target == "ja" and len(result) > budget and not re.search("[「『“]", result):
        # One uncertainty marker suffices. Keep the sentence-final hedge.
        return re.sub(r"(?:おそらく|たぶん)(?=[^。！？]*かもしれ(?:ません|ない))", "", result)
    if target != "en" or len(result.split()) <= budget or re.search(r"""["“‘«]""", result):
        return result
    for words, short in (
        ("in order to", "to"),
        ("at this point in time", "now"),
        ("a large number of", "many"),
        ("due to the fact that", "because"),
        ("as a result of", "because of"),
        ("prior to", "before"),
        ("in the event that", "if"),
        ("I would like to", "I'd like to"),
    ):
        pattern = rf"\b{words}\b"
        result = re.sub(
            pattern,
            lambda m, s=short: s[0].upper() + s[1:] if m[0][0].isupper() else s,
            result,
            flags=re.IGNORECASE,
        )
    return result


_SHORT_SUBTITLES = (
    ("机场将于本周五重新开始对外开放。", "Airport reopens Friday."),
    ("如果没有购票的话，是不能入场的。", "No tickets, no entry."),
)


def _short_subtitles(source, target, text, budget):
    """Use brief examples for independent clauses under pressure, never for drafts."""
    if source != "zh" or target != "en" or not budget:
        return False
    # Preserve real context for references, numbers, quoted speech and short facts.
    if re.search(
        r"^(?:这|那|前者|后者|其|他|她|它|上述|因此|所以|否则|对此)|"
        r"[0-9A-Z《「“]|百分之|如果|除非|只要|不能|不要|没有|不得|禁止",
        text,
    ):
        return False
    return budget <= len(re.findall(r"[\u4e00-\u9fff]", text)) * 0.5


def _messages(source, target, text, context, speech_budget=None):
    if not context and not speech_budget:
        return _prompt(source, target, text), ""
    zh, en = LANGUAGES[target]
    if speech_budget:
        if _short_subtitles(source, target, text, speech_budget):
            # Fixed target prefix: prefill two compact examples without decoding them.
            # The source is not truncated, even when the requested time is infeasible.
            examples = "\n".join(f"{i}. {s}" for i, (s, _) in enumerate(_SHORT_SUBTITLES, 1))
            prefix = "\n".join(f"{i}. {t}" for i, (_, t) in enumerate(_SHORT_SUBTITLES, 1))
            current = " ".join(_spoken_input(text).splitlines())
            return (
                f"逐行翻译为{zh}同传字幕，每行少于{speech_budget}词，去掉赘词，只输出译文："
                f"\n\n{examples}\n3. {current}",
                f"{prefix}\n3.",
            )
        # A speaking target, never a token limit. A complete thought may run over.
        chars = target in ("zh", "ja", "ko")
        if source in ("zh", "yue") or target == "zh":
            unit = "字" if chars else "词"
            numbering = "保留编号，" if context else ""
            instruction = (
                f"将以下口语逐行翻译成极简{zh}字幕，尽量不超过{speech_budget}个{unit}。"
                f"保留专名、数字、条件和否定，去掉赘词，{numbering}只输出译文："
            )
            if source == "zh":
                text = _spoken_input(text)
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
        instruction = (
            f"将以下文本逐行完整翻译为自然的{zh}，保留原意、细节和编号，只输出译文，不要额外解释："
        )
    else:
        instruction = (
            f"Translate each line in full into natural {en}. Preserve the details. "
            "Keep the numbering and output only the translation."
        )
    # Give the model a completed first line, but never sample or emit it again.
    current = " ".join(text.splitlines())
    if not context:
        return f"{instruction}\n\n{current}", ""
    previous, translated = context
    return f"{instruction}\n\n1. {previous}\n2. {current}", f"1. {translated}\n2."


def _numbers(text):
    """Compare short spoken ordinals and percentages with their printed equivalents."""
    digits = "零一二三四五六七八九"

    def numeral(match):
        prefix, value = match.groups()
        if "十" in value:
            ten, one = value.split("十")
            n = 10 * digits.index(ten or "一") + digits.index(one or "零")
        else:
            n = digits.index(value)
        return str(n) + ("%" if prefix == "百分之" else "")

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(
        r"(百分之|第)([一二三四五六七八九]?十[一二三四五六七八九]?|[零一二三四五六七八九])"
        r"(?![零一二三四五六七八九十百千万亿]|点[零一二三四五六七八九])",
        numeral,
        text,
    )
    text = re.sub(
        r"(?<![零一二三四五六七八九十百千万亿点])(二|三|四|五|六|七|八|九)(?=[个项次种条份台点])",
        lambda m: str(digits.index(m[0])),
        text,
    )
    text = re.sub(r"(?<=\d)\s*(?:percent\b|パーセント|%)", "%", text, flags=re.I)
    return sorted(re.findall(r"\d+(?:[.:/]\d+)*%?", text))


def _lost_detail(source, target, text, result):
    """Conservative retry signals, not an estimate of translation quality."""
    if source in ("zh", "yue") and target == "en":
        if lost_facts(text, result):
            return True
    elif _numbers(text) != _numbers(result):
        return True
    identifiers = re.findall(r"\b[A-Z][A-Z0-9-]+\b", text, re.ASCII)
    if any(term.casefold() not in result.casefold() for term in identifiers):
        return True
    if source in ("zh", "yue") and target in ("ja", "en"):
        if target == "en" and (
            re.search(r"[\u4e00-\u9fff]", result)
            or (text.endswith(("？", "?")) and "?" not in result)
            or (text.startswith(("什么是", "为什么", "怎么", "如何")) and "?" not in result)
        ):
            return True
        if "百分之" in text and not re.search(r"[%％]|percent|パーセント", result, re.I):
            return True
    if source in ("zh", "yue") and target == "ja" and has_negation(text):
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

    def __init__(self, ctx, *, experimental=False):
        self.state = ctx.RawArray("d", 4)
        self.experimental = experimental
        self.decode_margin = 0.020 if experimental else 0.012
        self.late_margin = 0.015 if experimental else 0.003

    def notify(self, busy, next_due):
        # Only the ASR scheduler writes these fields.
        self.state[1] = next_due
        self.state[0] = float(busy)

    def checkpoint(self, cancelled, *, prefill=False, partial=False):
        # Don't submit a long prefill immediately before the next live chunk.
        # A saturated ASR server must still let translation advance.
        # Browser packet pacing can put the next 200 ms block about 13 ms
        # either side of its prediction. Keep the gate closed across that
        # jitter, including the interval before the scheduler sets busy.
        margin = (0.035 if partial else 0.070) if prefill else self.decode_margin
        max_wait = 0.165 if prefill else 0.105
        start = perf_counter()
        now = start
        while True:
            due = self.state[1]
            if not self.state[0] and not (due > 0 and -self.late_margin <= due - now <= margin):
                break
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


def _warmup_repairs(path):
    _m4_decoder(path).warmup_repairs()


def _decode(path, slot, m4, draft, prompt, prefix, retain=None):
    def cancelled():
        return _cancel_flags is not None and _cancel_flags[slot]

    if cancelled():
        return None
    model, tokenizer = _load(path)
    from mlx_lm import stream_generate

    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
    )
    if prefix:
        tokens += tokenizer.encode(prefix, add_special_tokens=False)
    if m4:
        guesses = tokenizer.encode(draft, add_special_tokens=False) if draft else []
        decoder = _m4_decoder(path)
        # Only shorten the first reservation if we also guarantee an ASR
        # checkpoint after that first group, even if the client disconnects.
        partial = bool(
            _priority and _priority.experimental and (_priority.state[0] or _priority.state[1])
        )
        if _priority and _priority.checkpoint(cancelled, prefill=True, partial=partial):
            return None

        def checkpoint():
            return _priority.checkpoint(cancelled) if _priority else cancelled()

        options = {}
        if retain is not None:
            options["retain"] = retain
        if _priority and (partial or _priority.state[0] or _priority.state[1]):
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
    return result


def _leaked(text, context, result):
    if not context:
        return False
    previous, translated = context
    repeat = previous != text and len(translated) >= 12 and result.startswith(translated)
    return repeat or bool(re.search(r"(?:^|\n)\s*[123][.、]\s", result))


def _repair(path, slot, source, text, result, state):
    span = repair_span(text, result)
    if not span:
        fixed = restore_quantities(text, result)
        if fixed and not _lost_detail(source, "en", text, fixed):
            return fixed
        return ""
    size, ids, cache, marker = state
    _, tokenizer = _load(path)

    def decode(tokens):
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    raw = decode(ids)
    if raw.strip() != result:
        return ""
    # Tokenizers may attach a space to either side of the boundary. Only
    # reuse exact generated IDs; never retokenize an approximate prefix.
    left = raw[: len(raw) - len(raw.lstrip()) + span.start]
    for boundary in (left.rstrip(), left):
        if not boundary and span.start == 0 and marker is not None:
            prefix = []
            break
        prefix = tokenizer.encode(boundary, add_special_tokens=False)
        if prefix and ids[: len(prefix)] == prefix and decode(prefix) == boundary:
            break
    else:
        return ""

    def cancelled():
        return _cancel_flags is not None and _cancel_flags[slot]

    def checkpoint():
        return _priority.checkpoint(cancelled) if _priority else cancelled()

    def accept(tokens):
        joined = span.join(result, decode(prefix + tokens).lstrip())
        if joined and not _lost_detail(source, "en", text, joined):
            return joined
        return ""

    options = {} if prefix else {"prompt_token": marker}
    draft = span.draft(result)
    if draft:
        # Verify the auxiliary tokens and predict the next token in one
        # forward. Never use a draft that retokenizes the trusted prefix.
        guess = tokenizer.encode(draft, add_special_tokens=False)
        if guess[: len(prefix)] == prefix:
            options["draft"] = guess[len(prefix) :]
    return _m4_decoder(path).repair(
        cache, size, ids, len(prefix), tokenizer.eos_token_ids, checkpoint, accept, **options
    )


def _translate(path, source, target, text, slot, m4, draft, context=None, speech_budget=None):
    prompt, prefix = _messages(source, target, text, context, speech_budget)
    check_facts = source in ("zh", "yue") and target == "en"
    state = None

    def retain(prompt_size, ids, cache, marker=None):
        nonlocal state
        state = prompt_size, ids, cache, marker

    if m4 and check_facts and not speech_budget:
        result = _decode(path, slot, m4, draft, prompt, prefix, retain)
    else:
        result = _decode(path, slot, m4, draft, prompt, prefix)
    if result is None:
        return None
    example_leak = _short_subtitles(source, target, text, speech_budget) and (
        any(example in result for _, example in _SHORT_SUBTITLES)
        or re.search(r"(?:^|\n)\s*\d+[.、]\s", result)
    )
    invalid = not result or example_leak or _leaked(text, context, result)
    if check_facts and not invalid:
        result = restore_day(text, result)
    if invalid:
        if not (context or speech_budget):
            raise RuntimeError("Empty translation")
        prompt, prefix = _prompt(source, target, text), ""
    elif speech_budget:
        if not _lost_detail(source, target, text, result):
            return _spoken_result(target, result, speech_budget)
        prompt, prefix = _messages(source, target, text, context)
    elif check_facts and lost_facts(text, result):
        if state is not None:
            fixed = _repair(path, slot, source, text, result, state)
            if fixed is None or fixed:
                return fixed
        # A fixed preceding translation may bias the next date. Decode the
        # original sentence in isolation, never the faulty English hypothesis.
        prompt = (
            "将以下文本完整翻译为英语，准确保留日期、时间、数字、单位和否定关系，"
            f"只输出译文：\n\n{text}"
        )
        prefix = ""
    else:
        return result

    # A new instruction or context invalidates all target KV. Drop the
    # request-local state before the single full retry allocates another cache.
    state = None
    retry = _decode(path, slot, m4, "", prompt, prefix)
    if retry is None:
        return None
    if not retry or (prefix and _leaked(text, context, retry)):
        if invalid:
            raise RuntimeError("Empty or repeated translation")
        return result
    if check_facts:
        retry = restore_day(text, retry)
        if not invalid and _lost_detail(source, target, text, retry):
            return result
    return retry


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
async def translation_service(
    model_dir, language, capacity, *, m4=False, engine=None, experimental_scheduling=False
):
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
    priority = (
        ASRPriority(ctx, experimental=experimental_scheduling)
        if m4 and engine is not None
        else None
    )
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
        if m4 and worker.source in ("zh", "yue"):
            await asyncio.get_running_loop().run_in_executor(pool, _warmup_repairs, path)
        yield worker
    finally:
        if priority:
            engine.asr_activity = None
            priority.notify(False, 0)
        await asyncio.to_thread(pool.shutdown, cancel_futures=True)
