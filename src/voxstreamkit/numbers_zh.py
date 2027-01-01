"""Conservative display-only Chinese integer formatting. Never feeds the decoder."""

import re

_DIGITS = {c: str(i) for i, c in enumerate("零一二三四五六七八九")}
_DIGITS["〇"] = "0"
_SCALE = {"十": 10, "百": 100, "千": 1000}
_CHARS = "".join(_DIGITS) + "".join(_SCALE)
# Decide from the first unit character only. Once this character is committed,
# a later chunk cannot reinterpret a previously published number.
_MEASURE = re.compile(f"[{_CHARS}]+(?=[年月日号时分秒岁届米元吨克度次路多余万亿])")


def parse_integer(s: str) -> str:
    """Convert Chinese numeral characters, leaving ambiguous integers unchanged."""
    if all(c in _DIGITS for c in s):
        return "".join(_DIGITS[c] for c in s)
    value, previous, digit = 0, 10000, None
    zero = False
    for i, c in enumerate(s):
        if c in _DIGITS:
            if digit is not None:
                return s
            if _DIGITS[c] == "0":
                if not i or zero or previous <= 10:
                    return s
                zero = True
            else:
                digit = int(_DIGITS[c])
            continue
        scale = _SCALE[c]
        if not i and scale == 10:
            digit = 1
        if digit is None or scale >= previous:
            return s
        value += digit * scale
        previous, digit, zero = scale, None, False
    # Preserve colloquial abbreviations such as 一百二 and incomplete values.
    if (zero and digit is None) or (digit and previous > 10 and not zero):
        return s
    return str(value + (digit or 0))


def format_numbers(text: str, *, stable=False) -> str:
    """Render measured quantities and dates; withhold unresolved stable suffixes."""
    if stable:
        text = text.rstrip(_CHARS)

    def render(match):
        s = match[0]
        unit = text[match.end()]
        before = text[match.start() - 1] if match.start() else ""
        if len(s) == 1 and s in _DIGITS and unit not in "月日号":
            return s
        if before and before in "第几数两点":
            return s
        return parse_integer(s)

    return _MEASURE.sub(render, text)
