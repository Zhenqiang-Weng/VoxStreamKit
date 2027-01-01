"""Conservative checks for explicit facts in Chinese-to-English live translation."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .numbers_zh import parse_integer

_DAYS = {
    "前天": "the day before yesterday",
    "昨天": "yesterday",
    "今天": "today",
    "明天": "tomorrow",
    "后天": "the day after tomorrow",
}
_ZH_DAY = re.compile(r"(?<!大)(?:前天|昨天|今天|明天|后天)(?!性)")
_EN_DAY = re.compile(
    r"\b(?:(?:the )?day (?:before yesterday|after tomorrow)|yesterday|today|tomorrow|"
    r"tonight|this(?= (?:morning|afternoon|evening)\b))\b",
    re.I,
)
_ZH_PERIOD = re.compile("上午|早上|早晨|下午|晚上|凌晨")
_AM = re.compile(r"\bmorning\b|(?<=\d)\s*a\.?\s?m\b", re.I)
_PM = re.compile(
    r"\b(?:afternoon|evening|tonight|night)\b|(?<=\d)\s*p\.?\s?m\b|"
    r"\b(?:1[3-9]|2[0-3]):[0-5]\d\b",
    re.I,
)


def _day(match):
    word = match[0].lower()
    if word in ("this", "tonight"):
        return "today"
    return "the " + word if word.startswith("day ") else word


def _periods(source, result):
    expected = {
        "am" if m in ("上午", "早上", "早晨", "凌晨") else "pm" for m in _ZH_PERIOD.findall(source)
    }
    if not expected:
        return expected, set()
    time = _WORD_NUMBER.sub(_word_number, result.lower())
    actual = {name for name, pattern in (("am", _AM), ("pm", _PM)) if pattern.search(time)}
    return expected, actual


def restore_day(text, result):
    """Only substitute a single explicit day. Never infer a date from the prior turn."""
    days = _ZH_DAY.findall(text)
    periods = _ZH_PERIOD.findall(text)
    if len(days) != 1 or len(periods) != 1 or days[0] + periods[0] not in text:
        return result
    if re.search(
        r"明早|今晚|明晚|昨日|今日|明日|周|星期|[年月]|\d日|不是|并非|而是|[“「《\"]", text
    ):
        return result
    matches = list(_EN_DAY.finditer(result))
    if len(matches) != 1:
        return result
    match = matches[0]
    day = _DAYS[days[0]]
    if day == _day(match) or match[0].lower() == "tonight":
        return result
    expected, actual = _periods(text, result)
    if expected != actual:
        return result
    before, after = result[: match.start()], result[match.end() :]
    # Keep the time and the rest of the model's wording intact.
    period = re.match(r" (morning|afternoon|evening)\b", after, re.I)
    if period and day == "today":
        day = "this"
    if period and day.startswith("the day"):
        if not re.search(r"\d\s*[ap]\.?m\.?\s+$", before, re.I):
            return result
        after = after[period.end() :]  # "2:15 pm" already expresses "afternoon".
    if match[0][0].isupper():
        day = day.capitalize()
    return before + day + after


_CN = "零〇一二两三四五六七八九十百千"
_QUANTITY = re.compile(
    rf"(?:(?<=第)|(?<=百分之))[{_CN}]+|"
    rf"[{_CN}]{{2,}}(?=[，。！？,!?]|$)|"
    rf"[{_CN}]+(?=公斤|公里|小时|分钟|毫秒|[个份项次种条件台人张元度米楼层批号岁年月日点时分秒])"
)
_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth"
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUES = {w: i for i, w in enumerate(_WORDS)}
_VALUES.update({w: i for i, w in enumerate(_ORDINALS.split(), 1)})
_VALUES.update({w: 10 * i for i, w in enumerate(_TENS, 2)})
_WORD_NUMBER = re.compile(
    rf"\b(?:({'|'.join(_TENS)})[- ]({'|'.join(_WORDS[1:10])})|({'|'.join(_VALUES)}))\b"
)


def _word_number(match):
    if match[3]:
        return str(_VALUES[match[3]])
    return str(_VALUES[match[1]] + _VALUES[match[2]])


def _source_numbers(text):
    def numeral(m):
        return parse_integer(m[0].replace("两", "二"))

    # Resolve spoken decimals before interpreting 点 as a clock delimiter.
    text = re.sub(
        rf"([{_CN}]+)点([零〇一二三四五六七八九]+)(?=度|元|米|公斤|公里|%|[，。！？]|$)",
        lambda m: parse_integer(m[1].replace("两", "二")) + "." + parse_integer(m[2]),
        text,
    )
    text = _QUANTITY.sub(numeral, text)
    text = re.sub(r"百分之(\d+(?:\.\d+)?)", r"\1%", text)
    for fraction, minutes in (("一刻", "15"), ("半", "30"), ("三刻", "45")):
        text = re.sub(r"(?<=\d)点" + fraction, ":" + minutes, text)
    text = re.sub(r"(?<=\d)[点时](\d{1,2})分", lambda m: ":" + m[1].zfill(2), text)
    return re.sub(r"(?:负|零下)(?=\d)", "-", text)


def _english_numbers(text):
    text = _WORD_NUMBER.sub(_word_number, text.lower())
    text = re.sub(r"\bhalf past (\d{1,2})\b", r"\1:30", text)
    text = re.sub(r"(?<=\d)(?=[ap]\.?m\b)", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)\s*(?:percent\b|%)", "%", text)
    return re.sub(r"\b(?:minus|negative) (?=\d)", "-", text)


def _numbers(text):
    text = re.sub(r"(?<!\d)0(?=[1-9]:\d\d)", "", text)
    text = re.sub(r"(?<!\d)(1[3-9]|2[0-3])(?=:\d\d)", lambda m: str(int(m[1]) - 12), text)
    text = re.sub(r"(?<=\d):00\b", "", text)
    return sorted(re.findall(r"-?\d+(?:[.:/]\d+)*%?", text))


_EN_NEGATIVE = re.compile(
    r"\b(?:no(?!\.\s*\d)|not|never|without|neither|cannot|rather than|instead of|"
    r"avoid|forbidden|prohibited|unnecessary)\b|n['’]t\b",
    re.I,
)


def has_negation(text):
    text = re.sub(
        r"不得不|不能不|不可不|可不可以|有没有|差不多|不仅|不但|([\u4e00-\u9fff])不\1", "", text
    )
    return bool(
        re.search(
            r"没[有到去来做带收看听说]|还没|并不|从未|禁止|"
            r"不[必需用许准会能可去来带做要想是行对在得吃喝买卖再]|不喜欢|不同意|不接受|"
            r"并非|请勿|请别|别[把去来带做说]|"
            r"([\u4e00-\u9fff])[\u4e00-\u9fff]{1,3}不\1",
            text,
        )
    )


def _changed_relation(source, target):
    """Check explicit deadlines and percentage bases even if the values matched."""
    bounds = re.findall(r"\d+(?:点|时|日|号|:\d\d)[之以]?([前后])", source)
    if len(bounds) == 1:
        boundary = r"\bbefore\b" if bounds[0] == "前" else r"\b(?:after|later than)\b"
        if not re.search(boundary, target):
            return True
    # A 25% deposit and 25% of the deposit have different bases.
    if re.search(r"\d+%的(?:定金|订金|押金|首付|预付款|保证金)", source):
        if re.search(r"% of (?:the |a |your )?(?:deposit|down payment|advance payment)\b", target):
            return True
    return False


def lost_facts(text, result):
    """Signal a retry for a mismatch, without editing numbers or adding negations."""
    days = _ZH_DAY.findall(text)
    if days and sorted(_DAYS[d] for d in days) != sorted(map(_day, _EN_DAY.finditer(result))):
        return True
    expected, actual = _periods(text, result)
    if expected and expected != actual:
        return True
    if has_negation(text):
        negative = _EN_NEGATIVE.search(result)
        if not negative:
            return True
        # "Not today but tomorrow" must not become "not tomorrow but today".
        if len(days) > 1 and re.search(r"(?:不是|并非)" + days[0], text):
            clause = re.split(r"[,;]|\bbut\b", result[negative.end() :], maxsplit=1, flags=re.I)[0]
            day = _EN_DAY.search(clause)
            if day and _day(day) != _DAYS[days[0]]:
                return True
    source = _source_numbers(unicodedata.normalize("NFKC", text))
    values = _numbers(source)
    if not values:
        return bool(re.search(r"\d", result))
    target = _english_numbers(unicodedata.normalize("NFKC", result))
    if values != _numbers(target) or _changed_relation(source, target):
        return True
    # Keep floor numbers bound to their unit, even when English puts the location first.
    floors = re.findall(r"(\d+)[楼层]", source)
    if floors:
        translated = re.findall(r"(\d+)(?:st|nd|rd|th)? (?:floor|level)\b", target)
        if translated and sorted(floors) != sorted(translated):
            return True
    # A bag of numbers alone would accept "50, not 15" and "15, not 50" alike.
    negated = re.search(r"(?:不是|并非)(\d+(?:\.\d+)?%?)", source)
    if negated:
        other = re.search(r"(?:\bnot|n['’]t)\s+(\d+(?:\.\d+)?%?)", target)
        if other and negated[1] != other[1]:
            return True
    return False


_UNITS = {"元": "yuan", "分钟": "minutes", "公斤": "kg", "公里": "km", "米": "meters", "%": "%"}
_DECIMAL = r"\d+(?:\.\d+)?"


def restore_quantities(text, result):
    """Repair explicit relations with both original numbers still present."""
    source = _source_numbers(unicodedata.normalize("NFKC", text))
    deadline = re.fullmatch(
        rf"(?:请)?在(\d{{1,2}})(?:日|号)[之以]?前(?:付|支付|缴纳|交)({_DECIMAL})%"
        r"的(?:定金|订金|押金|首付|预付款|保证金)[。.]?",
        source,
    )
    if deadline and 1 <= int(deadline[1]) <= 31:
        # Bind the percentage and deadline separately. The inverse ("定金的
        # 25%") really does mean a fraction of the deposit and cannot match.
        share = re.fullmatch(
            rf"((?:Please )?(?:pay|make) ){re.escape(deadline[2])}% of (?:the |a |your )?"
            rf"(deposit|down payment|advance payment) (?:by|after|before)"
            rf"( the {deadline[1]}(?:st|nd|rd|th)\.?)",
            result,
            re.I,
        )
        if share:
            return f"{share[1]}a {share[2]} of {deadline[2]}% before{share[3]}"
        return ""

    pair = re.fullmatch(
        rf"[^,。!?;不非没无\d“”\"]*(?:不是|并非)({_DECIMAL})({'|'.join(_UNITS)}),"
        rf"(?:而)?是({_DECIMAL})\2[。.]?",
        source,
    )
    if not pair or pair[1] == pair[3]:
        return ""
    unit = _UNITS[pair[2]]
    # Match a single predicate, including elision of the second unit. Do
    # not change one side of a range, a quoted price or a second negation.
    match = re.fullmatch(
        rf"(?:[a-z]+ )+(?P<a>{_DECIMAL}) ?{unit}, not (?P<b>{_DECIMAL})(?: ?{unit})?\.?",
        result,
        re.I,
    )
    if not match or (match["a"], match["b"]) != (pair[1], pair[3]):
        return ""
    if len(_EN_NEGATIVE.findall(result)) != 1:
        return ""
    a, b = match.span("a")
    c, d = match.span("b")
    return result[:a] + match["b"] + result[b:c] + match["a"] + result[d:]


@dataclass(frozen=True)
class RepairSpan:
    """A single replaceable English span, never a suggested translation."""

    start: int
    end: int
    kind: str

    def draft(self, original):
        """Predict only the auxiliary words. The model predicts the verb."""
        if self.kind == "modal":
            return "There is no need to"
        if self.kind != "negation":
            return ""
        left = original[: self.start]
        if left.lower() == "please ":
            return left + "do"
        if left.lower().endswith((" has ", " have ", " had ")):
            return left + "not"
        if original[self.start : self.end].lower().endswith("ed"):
            return left + "did not"
        return ""

    def join(self, original, decoded):
        """Accept only a complete replacement of the same grammatical type."""
        left = original[: self.start]
        if not decoded.startswith(left):
            return ""
        change = decoded[self.start :]
        old = original[self.start : self.end]
        if self.kind == "period":
            if not re.fullmatch(r"[ap]\.?m", change, re.I):
                return ""
        elif self.kind == "number":
            if change.lower() in ("minus", "negative") and old[0].isdigit():
                return decoded + " " + original[self.start :]
            number = _english_numbers(change)
            if not re.fullmatch(r"-?\d+(?:[.:]\d+)?", number):
                return ""
            if original[self.end :].startswith("%"):
                decoded = left + number
        elif self.kind == "modal":
            # Lack of obligation is not a prohibition. Anchor the verb as
            # well as the modality before reusing the original object.
            if not re.fullmatch(
                r"(?:there(?: is|['’]s) no need to|no need to|you (?:do not|don['’]t) "
                r"(?:need|have) to|you need not|you needn['’]t) " + re.escape(old),
                change,
                re.I,
            ):
                return ""
        else:
            if left.lower() == "please " and change.lower() in ("do not", "don't", "don’t"):
                return decoded + " " + original[self.start :]
            # Require the same verb. Don't splice a fluent but unrelated clause
            # onto the original object, or change a prohibition into permission.
            negative = re.fullmatch(
                r"(?:(?:do|did|does|have|has|had) not|(?:do|did|does|have|has|had)n['’]t|not) "
                r"([a-z]+)",
                change,
                re.I,
            )
            if not negative:
                return ""
            verb = old.lower()
            forms = {verb}
            if verb.endswith("ed"):
                stem = verb[:-2]
                forms.update((stem, stem + "e"))
                if len(stem) > 2 and stem[-1] == stem[-2]:
                    forms.update((stem[:-1], stem[:-1] + "ed"))
            if negative[1].lower() not in forms:
                return ""
        return decoded + original[self.end :]


def repair_span(text, result):
    """Locate one unambiguous mismatch. Leave compound errors to full translation."""
    if re.search(r'["“”\n]', result):
        return None
    source = _source_numbers(unicodedata.normalize("NFKC", text))
    target = _english_numbers(unicodedata.normalize("NFKC", result))
    wanted = Counter(_numbers(source))
    seen = Counter(_numbers(target))
    expected, actual = _periods(text, result)
    period_error = bool(expected and expected != actual)
    negation_error = has_negation(text) and not _EN_NEGATIVE.search(result)
    if sum((period_error, negation_error, wanted != seen)) != 1:
        return None
    if _changed_relation(source, target):
        return None
    if period_error:
        markers = list(re.finditer(r"(?<=\d)\s*([ap]\.?m)\b", result, re.I))
        if len(expected) == len(actual) == len(markers) == 1:
            return RepairSpan(*markers[0].span(1), "period")
        return None
    if negation_error:
        if re.fullmatch(
            r"(?:今天|明天|后天)?(?:不用|不必|不需要)(?:到|去|来|带|交|付|买|提交|参加|返回)"
            r"[^,。!?;不没无“”\"]*[。.]?",
            source,
        ):
            verb = re.fullmatch(
                r"(Go|Come|Bring|Take|Pay|Buy|Submit|Attend|Return|Visit|Get|Send) [^,.;!?\n]+\.?",
                result,
            )
            if verb and not re.search(r"\b(?:but|and|or|if|unless)\b", result, re.I):
                return RepairSpan(0, verb.end(1), "modal")
        if re.search(r"[，,；;]|不用|不必|不需要|不是|并非|忘|错过|避免", text):
            return None
        if re.search(r"[,;]|\b(?:but|and|or|if|unless)\b", result, re.I):
            return None
        # Keep the subject (or politeness marker) and any existing auxiliary.
        verb = re.match(
            r"^(?:I|you|he|she|it|we|they|please) (?:ha(?:s|ve|d) )?([a-z]+)\b", result, re.I
        )
        if verb:
            return RepairSpan(*verb.span(1), "negation")
        return None
    extra = seen - wanted
    if extra.total() != 1 or (wanted - seen).total() != 1:
        return None
    value = next(iter(extra)).removesuffix("%")
    candidates = [
        m
        for pattern in (r"(?<![\w.:])-?\d+(?:[.:]\d+)?\b", _WORD_NUMBER.pattern)
        for m in re.finditer(pattern, result, re.I)
        if _english_numbers(m[0]) == value
    ]
    if len(candidates) == 1:
        return RepairSpan(*candidates[0].span(), "number")
    return None
