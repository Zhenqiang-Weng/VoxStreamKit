import pytest

from qwen_asr_streamkit.numbers_zh import format_numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("二〇二五年十二月三日", "2025年12月3日"),
        ("九十六米", "96米"),
        ("一千零四元", "1004元"),
        ("三零六路", "306路"),
        ("十九多", "19多"),
        ("七百六十五次", "765次"),
        ("几百元、三十一、十百米、一百二元", "几百元、三十一、十百米、一百二元"),
        ("第一百次、一句话、两个、三点一四米", "第一百次、一句话、两个、三点一四米"),
        ("今天 15 米", "今天 15 米"),
    ],
)
def test_number_display_is_idempotent_and_prefix_safe(text, expected):
    assert format_numbers(text) == expected
    assert format_numbers(expected) == expected
    confirmed = ""
    for i in range(1, len(text) + 1):
        current = format_numbers(text[:i], stable=True)
        assert current.startswith(confirmed)
        assert expected.startswith(current)
        confirmed = current
