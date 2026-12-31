import multiprocessing
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from voxstreamkit import translation as mt


def test_asr_gate_yields_only_for_pending_work_and_caps_wait(monkeypatch):
    clock = [10.0]
    gate = mt.ASRPriority(multiprocessing.get_context("spawn"))
    monkeypatch.setattr(mt, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(mt, "sleep", lambda delta: clock.__setitem__(0, clock[0] + delta))
    gate.notify(False, clock[0] + 0.025)
    assert not gate.checkpoint(lambda: False)
    assert clock[0] == 10.0
    assert not gate.checkpoint(lambda: False, prefill=True)
    assert 10.027 < clock[0] < 10.030
    gate.notify(True, 0)
    assert gate.checkpoint(lambda: True)
    start = clock[0]
    assert not gate.checkpoint(lambda: False)
    assert 0.105 <= clock[0] - start < 0.107
    assert gate.metrics()["yields"] == 2
    gate.notify(False, 0)
    assert not gate.checkpoint(lambda: False)
    assert gate.metrics()["yields"] == 2


def test_prefill_reserves_more_time_than_decode_but_cannot_starve(monkeypatch):
    clock = [10.0]
    gate = mt.ASRPriority(multiprocessing.get_context("spawn"))
    monkeypatch.setattr(mt, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(mt, "sleep", lambda delta: clock.__setitem__(0, clock[0] + delta))
    gate.notify(False, 10.060)
    assert not gate.checkpoint(lambda: False)
    assert not gate.checkpoint(lambda: False, prefill=True, partial=True)
    assert clock[0] == 10.0
    assert not gate.checkpoint(lambda: False, prefill=True)
    assert 10.062 < clock[0] < 10.065
    gate.notify(True, 0)
    start = clock[0]
    assert not gate.checkpoint(lambda: False, prefill=True)
    assert 0.165 <= clock[0] - start < 0.167


@pytest.mark.skipif(
    "mlx-m4" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="requires M4 and local translation weights",
)
def test_m4_translation_prefill_yields_without_changing_kv():
    path = Path("models/HY-MT1.5-1.8B-4bit")
    if not path.is_dir():
        pytest.skip("requires local translation weights")
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    decoder = mt._m4_decoder(path)
    _, tokenizer = mt._load(path)
    prompt, prefix = mt._messages(
        "zh", "en", "为什么要关注这一点？", ("现在我们来做个实验。", "Let's experiment."), 8
    )
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )
    ids += tokenizer.encode(prefix, add_special_tokens=False)
    tokens = mx.array(ids[:-1])[None]
    reference, grouped, aborted = [[KVCache() for _ in decoder.model.layers] for _ in range(3)]
    boundaries = []
    assert decoder._prefill(tokens, reference, None)
    assert decoder._prefill(
        tokens, grouped, lambda: boundaries.append(sum(bool(k.offset) for k in grouped))
    )
    assert boundaries == list(range(8, len(grouped), 8))
    for a, b in zip(reference, grouped, strict=True):
        for left, right in zip(a.state, b.state, strict=True):
            assert mx.array_equal(left, right).item()
    assert not decoder._prefill(tokens, aborted, lambda: True)
    assert sum(bool(k.offset) for k in aborted) == 8


def test_context_is_a_fixed_target_prefix_and_repetition_falls_back(monkeypatch):
    calls = []
    source = "换下一句。"
    context = ("上句原文。", "The previous sentence.")

    class Tokenizer:
        eos_token_ids = {0}

        def apply_chat_template(self, messages, **kwargs):
            return [messages[0]["content"]]

        def encode(self, text, **kwargs):
            return [text]

        def decode(self, tokens, **kwargs):
            return tokens[0]

    def generate(tokens, guesses, eos, checkpoint):
        calls.append((tokens, guesses))
        return [context[1] if len(calls) == 1 else "Next."]

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=None))
    monkeypatch.setattr(mt, "_load", lambda _: (None, Tokenizer()))
    monkeypatch.setattr(mt, "_m4_decoder", lambda _: SimpleNamespace(generate=generate))
    assert mt._translate("", "zh", "en", source, 0, True, "guess", context) == "Next."
    assert context[0] in calls[0][0][0] and source in calls[0][0][0]
    assert calls[0][0][1] == "1. The previous sentence.\n2."
    assert calls[1] == ([mt._prompt("zh", "en", source)], [])


def test_character_and_word_budgets_do_not_require_context():
    prompt, prefix = mt._messages("en", "ja", "Hello!", None, 12)
    assert "12 characters" in prompt and "Hello!" in prompt and not prefix
    prompt, prefix = mt._messages("zh", "en", "你好！", None, 6)
    assert "6个词" in prompt and "你好！" in prompt and not prefix
    assert mt._messages("zh", "en", "你好！", None) == (mt._prompt("zh", "en", "你好！"), "")


@pytest.mark.parametrize(
    "bad",
    ["Use M4 for 15 ms.", "Do not use M4 for 50 ms.", "Do not use it for 15 ms."],
)
def test_loss_of_negation_number_or_identifier_retries_without_speech_budget(monkeypatch, bad):
    source = "不要用M4运行15毫秒。"
    context = ("这里是说明书。", "Here are the instructions.")
    full = "Please do not use M4 for 15 ms."
    prompts = []
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **_: [messages[0]["content"]],
        encode=lambda text, **_: [text],
    )

    def generate(model, tokenizer, tokens, max_tokens):
        prompts.append(tokens)
        assert max_tokens == 192
        yield SimpleNamespace(finish_reason="stop", text=bad if len(prompts) == 1 else full)

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=generate))
    monkeypatch.setattr(mt, "_load", lambda _: (None, tokenizer))
    assert mt._translate("", "zh", "en", source, 0, False, "", context, 5) == full
    assert "5个词" in prompts[0][0] and "5个词" not in prompts[1][0]
    assert prompts[0][1] == prompts[1][1]
    assert not mt._lost_detail("zh", "en", source, full)
    assert mt._lost_detail("zh", "ja", "不能跑。", "走って。")
    assert not mt._lost_detail("zh", "ja", "不能跑。", "走れません。")
