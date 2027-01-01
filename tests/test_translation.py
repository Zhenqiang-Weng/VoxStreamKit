import multiprocessing
import os
import re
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


def test_translation_waits_through_packet_jitter_and_resumes_on_release(monkeypatch):
    gate = mt.ASRPriority(multiprocessing.get_context("spawn"), experimental=True)
    clock = [2.0]
    gate.notify(False, 2.018)

    def tick(delta):
        clock[0] += delta
        if clock[0] >= 2.070:
            gate.notify(False, 2.230)
        elif clock[0] >= 2.030:  # packet arrives 12 ms late
            gate.notify(True, 0)

    monkeypatch.setattr(mt, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(mt, "sleep", tick)
    assert not gate.checkpoint(lambda: False)
    assert 2.070 <= clock[0] < 2.072
    assert gate.metrics()["yields"] == 1
    gate.notify(False, clock[0] - 0.010)
    assert gate.checkpoint(lambda: True)
    assert gate.metrics()["yields"] == 1


def test_first_live_prefill_group_can_use_the_same_gap_as_later_groups(monkeypatch):
    gate = mt.ASRPriority(multiprocessing.get_context("spawn"), experimental=True)
    gate.notify(False, 1.050)
    monkeypatch.setattr(mt, "_priority", gate)
    monkeypatch.setattr(mt, "perf_counter", lambda: 1.0)
    monkeypatch.setattr(mt, "sleep", lambda _: pytest.fail("50 ms fits one group"))
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=None))
    tokenizer = SimpleNamespace(
        eos_token_ids={0},
        apply_chat_template=lambda *args, **kwargs: [1, 2],
        decode=lambda *args, **kwargs: "Ready.",
    )

    def generate(tokens, guesses, eos, checkpoint, *, prefill_checkpoint, retain=None):
        assert not prefill_checkpoint()
        return [3]

    monkeypatch.setattr(mt, "_load", lambda _: (None, tokenizer))
    monkeypatch.setattr(mt, "_m4_decoder", lambda _: SimpleNamespace(generate=generate))
    assert mt._translate("", "zh", "en", "准备好了。", 0, True, "") == "Ready."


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


@pytest.mark.skipif(
    "mlx-m4" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="requires M4 and local translation weights",
)
def test_m4_meeting_answer_keeps_date_time_and_floor_in_context():
    path = Path("models/HY-MT1.5-1.8B-4bit")
    if not path.is_dir():
        pytest.skip("requires local translation weights")
    context = ("明天的会议几点开始？", "What time does the meeting start tomorrow?")
    answer = mt._translate(path, "zh", "en", "明天上午九点在二楼开会。", 0, True, "", context)
    assert "tomorrow" in answer.lower() and "this morning" not in answer.lower()
    assert re.search(r"(?:9|nine)\b.*(?:morning|a\.?m\b)|morning.*(?:9|nine)\b", answer, re.I)
    assert re.search(r"(?:2nd|second) floor|floor 2\b", answer, re.I)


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

    def generate(tokens, guesses, eos, checkpoint, *, retain=None):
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


def test_spoken_prompt_removes_discourse_only_in_speech_mode():
    source = "简单来说，如果说你没有带上M4，需要等15分钟。"
    normal, _ = mt._messages("zh", "en", source, None)
    short, _ = mt._messages("zh", "en", source, None, 7)
    assert source in normal
    assert "如果你没有带上M4，需要等15分钟。" in short
    assert "简单来说" not in short and "7个词" in short
    quoted = "简单来说，“讲一讲”是本节课的标题。"
    assert mt._spoken_input(quoted) == quoted


def test_spoken_output_over_budget_preserves_facts_and_may_still_overrun():
    text = "In order to use M4, do not wait more than 12 seconds."
    compact = mt._spoken_result("en", text, 4)
    assert compact == "To use M4, do not wait more than 12 seconds."
    assert mt._spoken_result("en", text, 22) == text
    assert mt._spoken_result("ja", text, 4) == text
    assert mt._spoken_result("en", 'He said "in order to" three times.', 4).count("in order") == 1
    assert mt._lost_detail("zh", "en", "大概百分之五十。", "Some of them.")
    assert mt._lost_detail("zh", "en", "什么时候开始？", "It starts today.")
    assert not mt._lost_detail("zh", "en", "什么时候开始？", "When does it start?")
    assert mt._lost_detail("zh", "en", "不可以。", "不可以。")


def test_spoken_numeric_guard_matches_printed_forms_without_permitting_changed_values():
    source = "第三项没有超过百分之九十。"
    assert not mt._lost_detail("zh", "ja", source, "3番目は90％を超えていない。")
    assert not mt._lost_detail("zh", "en", source, "Item 3 does not exceed 90 percent.")
    for bad in [
        "Item 4 does not exceed 90 percent.",
        "Item 3 does not exceed 9 percent.",
        "Item 3 does not exceed 90.",
        "Item 3 exceeds 90 percent.",
    ]:
        assert mt._lost_detail("zh", "en", source, bad)
    assert not mt._lost_detail("zh", "ja", "五个步骤，第二十项。", "5つの手順、20番目。")
    assert not mt._lost_detail("zh", "ja", "第三点，百分之九十。", "特に3番目の点は90％。")
    assert mt._lost_detail("zh", "ja", "失败率是百分之九。", "失敗率は90％。")


def test_brief_subtitle_prefix_is_only_used_for_independent_clauses():
    context = ("这个港口已经关闭。", "This port has closed.")
    standalone = "市区的公共交通已经恢复正常。"
    prompt, prefix = mt._messages("zh", "en", standalone, context, 5)
    assert standalone in prompt and prefix.endswith("3.")
    assert mt._messages("zh", "en", standalone, context, 14)[1].endswith("2.")
    for s in ("这意味着很快就能重新出发。", "卡车要绕行35公里。", "如果你错过了最后一班车，"):
        prompt, prefix = mt._messages("zh", "en", s, context, 4)
        assert context[0] in prompt and context[1] in prefix
    assert not mt._short_subtitles("zh", "ja", standalone, 4)
    assert not mt._short_subtitles("zh", "en", standalone, None)
    assert mt._lost_detail("zh", "en", "只看质量不看价格。", "Choose quality and price.")
    assert not mt._lost_detail("zh", "en", "只看质量不看价格。", "Choose quality, not price.")
    assert mt._lost_detail("zh", "en", "什么是大语言模型。", "Large language model.")


def test_style_example_cannot_be_returned_as_spoken_text(monkeypatch):
    source = "今年的参赛人数又增加了很多。"
    calls = []
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **_: [messages[0]["content"]],
        encode=lambda text, **_: [text],
    )

    def generate(model, tokenizer, tokens, max_tokens):
        calls.append(tokens)
        text = mt._SHORT_SUBTITLES[0][1] if len(calls) == 1 else "Many more entered this year."
        yield SimpleNamespace(finish_reason="stop", text=text)

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(stream_generate=generate))
    monkeypatch.setattr(mt, "_load", lambda _: (None, tokenizer))
    text = mt._translate("", "zh", "en", source, 0, False, "", None, 4)
    assert text == "Many more entered this year."
    assert len(calls) == 2 and calls[1] == [mt._prompt("zh", "en", source)]


def test_compact_japanese_keeps_uncertainty_and_numbers():
    sentence = "おそらく90％の人は知らないかもしれません。"
    assert mt._spoken_result("ja", sentence, 12) == "90％の人は知らないかもしれません。"
    assert mt._spoken_result("ja", "おそらく雨です。", 5) == "おそらく雨です。"
    assert mt._spoken_result("ja", "「" + sentence + "」", 6) == "「" + sentence + "」"


@pytest.mark.parametrize(
    ("text", "correct", "incorrect"),
    [
        (
            "明天上午九点在二楼开会。",
            "The meeting is at 9 o’clock tomorrow morning on the second floor.",
            (
                "The meeting is at 9 o’clock this morning on the second floor.",
                "The meeting is at 9 a.m. on the second floor.",
                "Meet tomorrow at 9 p.m. on the second floor.",
                "Meet tomorrow at 8 a.m. on the second floor.",
                "Meet tomorrow at 9 a.m. on the third floor.",
            ),
        ),
        (
            "明天下午三点半开会。",
            "We meet at 3:30 p.m. tomorrow.",
            ("We meet at 3:30 a.m. tomorrow.", "We meet at 3 tomorrow afternoon."),
        ),
        (
            "后天上午九点零五分出发。",
            "We leave at 9:05 a.m. the day after tomorrow.",
            ("We leave at 9:05 a.m. tomorrow.", "We leave at 9:50 in the morning after tomorrow."),
        ),
        (
            "价格不是十五元，是五十元。",
            "The price is 50 yuan, not 15.",
            ("The price is 15 yuan, not 50.", "The price is 15 or 50 yuan."),
        ),
        (
            "请把十二份材料送到三楼。",
            "Take twelve copies to the third floor.",
            ("Take twenty copies to the third floor.", "Take 12 copies to the second floor."),
        ),
        (
            "他还没到。",
            "He hasn’t arrived yet.",
            ("He has arrived.",),
        ),
        (
            "明天不需要到办公室。",
            "You don't need to come to the office tomorrow.",
            ("Come to the office tomorrow.",),
        ),
        (
            "请不要在下午五点前付款。",
            "Please do not pay before 5 PM.",
            ("Please pay before 5 PM.", "Please don't pay before 5 AM."),
        ),
    ],
)
def test_zh_en_facts(text, correct, incorrect):
    assert not mt._lost_detail("zh", "en", text, correct)
    for translation in incorrect:
        assert mt._lost_detail("zh", "en", text, translation), translation


@pytest.mark.parametrize(
    ("text", "translation"),
    [
        ("好，我们十二点在门口见。", "Okay, we'll meet at the door at twelve o’clock."),
        ("明天上午九点在二楼开会。", "Meet at 9:00 AM tomorrow on the 2nd floor."),
        ("明天下午三点半开会。", "We meet at 15:30 tomorrow."),
        ("结束后，我们一起吃午饭吧。", "After the session, let's have lunch together."),
        ("他不得不走。", "He had to leave."),
        ("是不是需要带身份证？", "Do I need my ID?"),
        ("差不多到了。", "We're almost there."),
        ("不仅要快，还要准。", "Speed and accuracy both matter."),
    ],
)
def test_no_unnecessary_fact_retry(text, translation):
    assert not mt._lost_detail("zh", "en", text, translation)


@pytest.mark.parametrize("budget", [None, 6])
def test_single_day_conflict_fixed_before_playback_without_second_decode(monkeypatch, budget):
    context = ("明天的会议几点开始？", "What time does the meeting start tomorrow?")
    calls = []

    def decode(*args):
        calls.append(args)
        return "The meeting is at 9 o’clock this morning on the second floor."

    monkeypatch.setattr(mt, "_decode", decode)
    result = mt._translate("", "zh", "en", "明天上午九点在二楼开会。", 0, True, "", context, budget)
    assert result == "The meeting is at 9 o’clock tomorrow morning on the second floor."
    assert len(calls) == 1


def test_restore_day_requires_one_unambiguous_reference_and_matching_period():
    assert (
        mt.restore_day("后天下午两点十五分见。", "See you at 2:15 pm tomorrow afternoon.")
        == "See you at 2:15 pm the day after tomorrow."
    )
    assert (
        mt.restore_day("今天上午九点到。", "Tomorrow morning at nine.") == "This morning at nine."
    )
    for text, result in (
        ("明天上午见。", "See you this afternoon."),
        ("明天上午见。", "See you this morning or tomorrow."),
        ("今天改到明天上午。", "Move it to this morning."),
        ("他说“明天上午”。", 'He said "this morning".'),
        ("下午三点见。", "See you tomorrow afternoon."),
    ):
        assert mt.restore_day(text, result) == result


@pytest.mark.parametrize(
    ("text", "bad", "good"),
    [
        ("明天上午见。", "See you in the morning.", "See you tomorrow morning."),
        ("三楼，十五号。", "Second floor, No. 15.", "Third floor, No. 15."),
        ("请不要带手机。", "Please bring your phone.", "Don't bring your phone."),
        ("不是今天，是明天。", "Not tomorrow, but today.", "Not today, but tomorrow."),
        ("价格不是十五元，是五十元。", "It's 15, not 50.", "It's 50, not 15."),
    ],
)
def test_unbudgeted_fact_mismatch_drops_draft_and_context_for_retry(monkeypatch, text, bad, good):
    calls = []

    def decode(path, slot, m4, draft, prompt, prefix, retain=None):
        calls.append((draft, prompt, prefix))
        return bad if len(calls) == 1 else good

    monkeypatch.setattr(mt, "_decode", decode)
    context = ("上一句。", "Previous.")
    assert mt._translate("", "zh", "en", text, 0, True, "guess", context) == good
    assert len(calls) == 2
    assert calls[0][0] and calls[0][2]
    assert not calls[1][0] and not calls[1][2]
    assert text in calls[1][1] and context[0] not in calls[1][1]


@pytest.mark.parametrize("retry", [None, "Pay 55 yuan."])
def test_unbudgeted_fact_retry_cancellable_and_bounded(monkeypatch, retry):
    first = "Pay 50 yuan."
    replies = iter([first, retry])
    monkeypatch.setattr(mt, "_decode", lambda *args: next(replies))
    result = mt._translate("", "zh", "en", "支付十五元。", 0, False, "")
    assert result == (first if retry else None)


def test_signed_decimal_percentages_and_number_roles():
    for text, good, bad in (
        ("气温零下三点五度。", "Minus 3.5 degrees.", "3.5 degrees."),
        ("百分之十五。", "Fifteen percent.", "Fifty percent."),
        ("总数不是一百零二，是一百二十。", "120, not 102.", "102, not 120."),
        ("下午三点一刻到十楼。", "10th floor at 3:15PM.", "10th floor at 3:50 PM."),
        ("明天上午九点去二楼。", "2nd floor at 09:00 AM tomorrow.", "9th floor at 2 AM tomorrow."),
    ):
        assert not mt._lost_detail("zh", "en", text, good), good
        assert mt._lost_detail("zh", "en", text, bad), bad


def test_deadline_and_percentage_base_are_checked_separately():
    text = "请在十号前支付百分之二十五的定金。"
    assert not mt._lost_detail("zh", "en", text, "Pay a 25% deposit before the 10th.")
    for bad in (
        "Pay 25% of the deposit before the 10th.",
        "Pay a 25% deposit after the 10th.",
        "Pay 25% of the deposit by the 10th.",
    ):
        assert mt._lost_detail("zh", "en", text, bad)
    assert mt._lost_detail("zh", "en", "请在九点后到。", "Please arrive before nine.")
    assert not mt._lost_detail("zh", "en", "请在九点后到。", "Please arrive after nine.")
    assert not mt._lost_detail("zh", "en", "退回定金的25%。", "Refund 25% of the deposit.")


@pytest.mark.parametrize(
    ("source", "old", "continuation", "expected"),
    [
        ("下午三点半见。", "Meet at 3:30 am.", "Meet at 3:30 pm", "Meet at 3:30 pm."),
        ("要十二张票。", "I need twenty tickets.", "I need twelve", "I need twelve tickets."),
        ("温度是零下三点五度。", "It's 3.5 degrees.", "It's minus", "It's minus 3.5 degrees."),
        ("打折百分之十五。", "Save 5% now.", "Save fifteen", "Save 15% now."),
        (
            "我没有取消订单。",
            "I cancelled the order.",
            "I did not cancel",
            "I did not cancel the order.",
        ),
        (
            "请不要在五点前付款。",
            "Please pay before 5.",
            "Please do not",
            "Please do not pay before 5.",
        ),
        (
            "明天不需要到办公室。",
            "Go to the office tomorrow.",
            "There is no need to go",
            "There is no need to go to the office tomorrow.",
        ),
        (
            "今天不用带电脑。",
            "Bring your laptop today.",
            "You don't need to bring",
            "You don't need to bring your laptop today.",
        ),
    ],
)
def test_local_repair_preserves_suffix_and_rechecks_joined_output(
    source, old, continuation, expected
):
    span = mt.repair_span(source, old)
    assert span is not None
    assert not span.join(old, "Unrelated text")
    assert span.join(old, continuation) == expected
    assert not mt._lost_detail("zh", "en", source, expected)


@pytest.mark.parametrize(
    ("text", "result"),
    [
        ("不要带护照，只带身份证。", "Please bring your passport and ID."),
        ("请在十号前付百分之二十五的定金。", "Pay 25% of the deposit by the 10th."),
        ("不是十五元，是五十元。", "It is 15 yuan, not 50."),
        ("请拿十二张票和三份资料。", "Please take 10 tickets and four documents."),
        ("请拿十二张票和三份资料。", "Please take 3 tickets and 3 documents."),
        ("他明天不需要到办公室。", "He will go to the office tomorrow."),
        ("明天不需要到办公室，但要交报告。", "Go to the office tomorrow and submit a report."),
        ("明天不需要到办公室。", "Go to the office tomorrow or send an email."),
        ("请不要忘记带护照。", "Please remember to take your passport."),
        ("请不要在下午五点前付款。", "Please pay before 5 am."),
    ],
)
def test_local_repair_rejects_ambiguous_edits(text, result):
    assert mt.repair_span(text, result) is None


def test_modal_repair_cannot_change_verb_or_turn_permission_into_a_prohibition():
    result = "Attend the meeting."
    span = mt.repair_span("不用参加会议。", result)
    for wrong in ("You must not attend", "Do not attend", "No need to cancel", "No need to"):
        assert not span.join(result, wrong)
    assert span.join(result, "No need to attend") == "No need to attend the meeting."


@pytest.mark.parametrize(
    ("text", "original", "expected"),
    [
        ("我没有打开窗户。", "I opened the window.", "I did not"),
        ("她还没到。", "She has arrived.", "She has not"),
        ("请不要带电脑。", "Please bring your laptop.", "Please do"),
        ("不用买票。", "Buy a ticket.", "There is no need to"),
    ],
)
def test_negative_drafts_stop_before_the_last_prediction(text, original, expected):
    span = mt.repair_span(text, original)
    assert span.draft(original) == expected
    assert not span.join(original, expected)


@pytest.mark.parametrize("mode", ["verified", "wrong-verb", "prohibition", "no-marker"])
def test_leading_repair_requires_marker_and_verified_modality(monkeypatch, mode):
    source = "不用买票。"
    original = "Buy a ticket."
    correct = "There is no need to buy a ticket."
    calls = []
    tokenizer = SimpleNamespace(
        encode=lambda s, **_: list(map(ord, s)),
        decode=lambda ids, **_: "".join(map(chr, ids)),
        eos_token_ids={0},
    )

    def decode(path, slot, m4, draft, prompt, prefix, retain=None):
        calls.append(prompt)
        if retain:
            retain(20, tokenizer.encode(original), [], None if mode == "no-marker" else 0)
            return original
        return correct

    def repair(cache, size, ids, start, eos, checkpoint, accept, *, prompt_token, draft):
        assert start == 0 and prompt_token == 0 and mode != "no-marker"
        assert tokenizer.decode(draft) == "There is no need to"
        choices = {
            "verified": "There is no need to buy",
            "wrong-verb": "There is no need to sell",
            "prohibition": "You must not buy",
        }
        return accept(tokenizer.encode(choices[mode]))

    monkeypatch.setattr(mt, "_decode", decode)
    monkeypatch.setattr(mt, "_load", lambda _: (None, tokenizer))
    monkeypatch.setattr(mt, "_m4_decoder", lambda _: SimpleNamespace(repair=repair))
    assert mt._translate("", "zh", "en", source, 0, True, "") == correct
    assert len(calls) == (1 if mode == "verified" else 2)


@pytest.mark.parametrize(
    ("source", "bad", "good"),
    [
        ("价格不是十五元，是五十元。", "It is 15 yuan, not 50.", "It is 50 yuan, not 15."),
        ("并非6公里，而是12公里。", "It is 6 km, not 12 km.", "It is 12 km, not 6 km."),
        (
            "请在十号前支付百分之二十五的定金。",
            "Please pay 25% of the deposit by the 10th.",
            "Please pay a deposit of 25% before the 10th.",
        ),
        (
            "在二十一日之前交8%的首付。",
            "Make 8% of your down payment after the 21st.",
            "Make a down payment of 8% before the 21st.",
        ),
    ],
)
def test_same_values_bound_to_wrong_roles(source, bad, good):
    assert mt.lost_facts(source, bad)
    assert mt.restore_quantities(source, bad) == good
    assert not mt._lost_detail("zh", "en", source, good)
    assert not mt.restore_quantities(source, good)


def test_quantity_repair_requires_two_explicit_matching_values_and_units():
    price = "It is 15 yuan, not 50."
    for source in (
        "不是十五元，是五十米。",
        "不是十五元，是六十元。",
        "不是十五元，是五十元，再加三元。",
        "他说“不是十五元，是五十元”。",
        "不是五十元，是十五元。",
    ):
        assert not mt.restore_quantities(source, price)
    for bad in (
        "It is 15 kg, not 50.",
        "It is 15 yuan, not 50 kg.",
        "It's not 15 yuan, not 50.",
        "It is 15 yuan, not 50, plus tax.",
    ):
        assert not mt.restore_quantities("不是十五元，是五十元。", bad)
    for source in (
        "请在十号前支付定金的25%。",
        "请在十号后支付25%的定金。",
        "请在十号前支付20%的定金。",
        "请在十一号前支付25%的定金。",
        "请不要在十号前支付25%的定金。",
    ):
        assert not mt.restore_quantities(source, "Pay 25% of the deposit by the 10th.")


@pytest.mark.parametrize("mode", ["success", "cancel", "unverified", "boundary"])
def test_kv_repair_only_for_identical_generated_prefix(monkeypatch, mode):
    original = "Meet at 3:30 am."
    good = "Meet at 3:30 pm."
    calls, repairs = [], []
    cache = [object()]
    ids = list(map(ord, original))
    tokenizer = SimpleNamespace(
        encode=lambda s, **_: [0] if mode == "boundary" else list(map(ord, s)),
        decode=lambda tokens, **_: "".join(map(chr, tokens)),
        eos_token_ids={0},
    )

    def decode(path, slot, m4, draft, prompt, prefix, retain=None):
        calls.append(prompt)
        if retain:
            retain(20, ids, cache)
            return original
        return good

    def repair(layers, size, output, start, eos, checkpoint, accept):
        repairs.append(start)
        assert layers is cache and output == ids and size == 20
        assert not checkpoint()
        assert not accept(list(map(ord, " am")))
        if mode == "cancel":
            return None
        if mode == "unverified":
            return accept(list(map(ord, " yesterday")))
        return accept(list(map(ord, " pm")))

    monkeypatch.setattr(mt, "_decode", decode)
    monkeypatch.setattr(mt, "_load", lambda _: (None, tokenizer))
    monkeypatch.setattr(mt, "_m4_decoder", lambda _: SimpleNamespace(repair=repair))
    result = mt._translate("", "zh", "en", "下午三点半见。", 0, True, "")
    assert result == (None if mode == "cancel" else good)
    assert repairs == ([] if mode == "boundary" else [len("Meet at 3:30")])
    assert len(calls) == (2 if mode in ("boundary", "unverified") else 1)
    if len(calls) == 2:
        assert calls[0] != calls[1]


@pytest.mark.skipif(
    "mlx-m4" not in os.getenv("VOXSTREAMKIT_TEST_DEVICES", "").split(","),
    reason="requires M4 and local translation weights",
)
@pytest.mark.parametrize("leading", [False, True])
def test_m4_local_repair_matches_clean_kv_for_same_token_prefix(leading):
    path = Path("models/HY-MT1.5-1.8B-4bit")
    if not path.is_dir():
        pytest.skip("requires local translation weights")
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    decoder = mt._m4_decoder(path)
    _, tokenizer = mt._load(path)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": mt._prompt("zh", "en", "请不要在下午五点前付款。")}],
        add_generation_prompt=True,
    )
    answer = tokenizer.encode("Please pay before 5 pm.", add_special_tokens=False)
    boundary = 0 if leading else len(tokenizer.encode("Please", add_special_tokens=False))
    assert 0 <= boundary < len(answer)

    def advance(steps):
        kv = [KVCache() for _ in decoder.model.layers]
        assert decoder._prefill(mx.array(prompt[:-1])[None], kv, None)
        for token in steps:
            mx.eval(decoder.step(mx.array([token]), kv))
        return kv

    stale = advance(prompt[-1:] + answer + [next(iter(tokenizer.eos_token_ids))])
    correct = prompt[-1:] + answer[:boundary]
    fresh = advance(correct[:-1])
    expected = decoder.step(mx.array(correct[-1:]), fresh, reject=answer[boundary]).item()
    actual = decoder.repair(
        stale,
        len(prompt),
        answer,
        boundary,
        set(),
        lambda: False,
        lambda ids: str(ids[0]),
        prompt_token=prompt[-1],
    )
    assert int(actual) == expected != answer[boundary]
    for a, b in zip(stale, fresh, strict=True):
        assert a.offset == b.offset == len(prompt) + boundary
        for x, y in zip(a.keys_and_values(), b.keys_and_values(), strict=True):
            assert mx.array_equal(x, y).item()
