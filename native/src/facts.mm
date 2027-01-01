#include "facts.hpp"
#import <Foundation/Foundation.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace voxstreamkit::facts {
namespace {
using Match = NSTextCheckingResult*;

NSRegularExpression* re(NSString* pattern) {
    auto expr = [NSRegularExpression regularExpressionWithPattern:pattern
                                                          options:NSRegularExpressionCaseInsensitive
                                                            error:nil];
    if (!expr) throw std::logic_error("Invalid fact check");
    return expr;
}
NSArray<NSTextCheckingResult*>* all(NSString* text, NSString* pattern) {
    return [re(pattern) matchesInString:text options:0 range:NSMakeRange(0, text.length)];
}
bool has(NSString* text, NSString* pattern) {
    return [re(pattern) firstMatchInString:text options:0 range:NSMakeRange(0, text.length)] != nil;
}
NSString* sub(NSString* text, NSString* pattern, NSString* replacement) {
    return [re(pattern) stringByReplacingMatchesInString:text
                                                 options:0
                                                   range:NSMakeRange(0, text.length)
                                            withTemplate:replacement];
}
NSString* group(NSString* text, Match m, unsigned index = 0) {
    return [text substringWithRange:[m rangeAtIndex:index]];
}
template <class F> NSString* mapped(NSString* text, NSString* pattern, F f) {
    NSMutableString* output = [text mutableCopy];
    for (Match m in [all(text, pattern) reverseObjectEnumerator])
        [output replaceCharactersInRange:m.range withString:f(m)];
    return output;
}

NSString* day(NSString* value) {
    NSDictionary* days = @{
        @"前天" : @"the day before yesterday",
        @"昨天" : @"yesterday",
        @"今天" : @"today",
        @"明天" : @"tomorrow",
        @"后天" : @"the day after tomorrow"
    };
    if (days[value]) return days[value];
    auto word = value.lowercaseString;
    if ([word isEqual:@"tonight"] || [word isEqual:@"this"]) return @"today";
    return [word hasPrefix:@"day "] ? [@"the " stringByAppendingString:word] : word;
}

constexpr unsigned morning = 1, afternoon = 2;
unsigned source_period(NSString* text) {
    return (has(text, @"上午|早上|早晨|凌晨") ? morning : 0) |
           (has(text, @"下午|晚上") ? afternoon : 0);
}
unsigned english_period(NSString* text) {
    return (has(text, @"\\bmorning\\b|(?<=\\d)\\s*a\\.?\\s?m\\b") ? morning : 0) |
           (has(text, @"\\b(afternoon|evening|tonight|night)\\b|(?<=\\d)\\s*p\\.?\\s?m\\b|"
                      @"\\b(1[3-9]|2[0-3]):[0-5]\\d\\b")
                ? afternoon
                : 0);
}

NSString* repair_day(NSString* source, NSString* text, NSArray* days, NSArray* translated) {
    if (days.count != 1 || translated.count != 1 || !source_period(source) ||
        source_period(source) != english_period(text))
        return text;
    auto periods = all(source, @"上午|早上|早晨|凌晨|下午|晚上");
    if (periods.count != 1 || NSMaxRange([days[0] range]) != periods[0].range.location ||
        has(source, @"明早|今晚|明晚|昨日|今日|明日|周|星期|[年月]|\\d日|不是|并非|而是|[“「《\"]"))
        return text;
    Match m = translated[0];
    auto desired = day(group(source, days[0]));
    auto old = group(text, m);
    if ([desired isEqual:day(old)] || [old.lowercaseString isEqual:@"tonight"]) return text;
    auto before = [text substringToIndex:m.range.location];
    auto after = [text substringFromIndex:NSMaxRange(m.range)];
    auto period = all(after, @"^ (morning|afternoon|evening)\\b").firstObject;
    if (period && [desired isEqual:@"today"]) desired = @"this";
    if (period && [desired hasPrefix:@"the day"]) {
        if (!has(before, @"\\d\\s*[ap]\\.?m\\.?\\s+$")) return text;
        after = [after substringFromIndex:NSMaxRange(period.range)];
    }
    if ([NSCharacterSet.uppercaseLetterCharacterSet characterIsMember:[old characterAtIndex:0]])
        desired = [[[desired substringToIndex:1] uppercaseString]
            stringByAppendingString:[desired substringFromIndex:1]];
    return [NSString stringWithFormat:@"%@%@%@", before, desired, after];
}

NSString* integer(NSString* input) {
    auto s = sub(sub(input, @"两", @"二"), @"〇", @"零");
    auto digits = @"零一二三四五六七八九";
    int value = 0, digit = -1, previous = 10000;
    bool simple = !has(s, @"[十百千]"), zero = false;
    NSMutableString* output = [NSMutableString string];
    for (NSUInteger i = 0; i < s.length; ++i) {
        auto c = [s substringWithRange:NSMakeRange(i, 1)];
        auto d = [digits rangeOfString:c].location;
        if (d != NSNotFound) {
            if (simple)
                [output appendFormat:@"%lu", (unsigned long)d];
            else if (d == 0)
                zero = true;
            else if (digit >= 0)
                return input;
            else
                digit = int(d);
        } else {
            int scale = [c isEqual:@"十"] ? 10 : [c isEqual:@"百"] ? 100 : 1000;
            if (!i && scale == 10) digit = 1;
            if (digit < 0 || scale >= previous) return input;
            value += digit * scale;
            previous = scale;
            zero = false;
            digit = -1;
        }
    }
    if (simple) return output;
    if ((zero && digit < 0) || (digit > 0 && previous > 10 && !zero)) return input;
    return [NSString stringWithFormat:@"%d", value + std::max(0, digit)];
}

NSString* chinese_numbers(NSString* text) {
    auto s = mapped(text,
                    @"([零〇一二两三四五六七八九十百千]+)点([零〇一二三四五六七八九]+)"
                    @"(?=度|元|米|公斤|公里|%|[，。！？]|$)",
                    [&](Match m) {
                        return [NSString stringWithFormat:@"%@.%@", integer(group(text, m, 1)),
                                                          integer(group(text, m, 2))];
                    });
    s = mapped(s,
               @"(?:(?<=第)|(?<=百分之))[零〇一二两三四五六七八九十百千]+|"
               @"[零〇一二两三四五六七八九十百千]+(?=公斤|公里|小时|分钟|毫秒|["
               @"个份项次种条件台人张元度米楼层批号岁年月日点时分秒])",
               [&](Match m) { return integer(group(s, m)); });
    s = sub(s, @"百分之(\\d+(?:\\.\\d+)?)", @"$1%");
    s = sub(s, @"(?<=\\d)点一刻", @":15");
    s = sub(s, @"(?<=\\d)点半", @":30");
    s = sub(s, @"(?<=\\d)点三刻", @":45");
    s = mapped(s, @"(?<=\\d)[点时](\\d{1,2})分", [&](Match m) {
        return [NSString stringWithFormat:@":%02d", group(s, m, 1).intValue];
    });
    return sub(s, @"(?:负|零下)(?=\\d)", @"-");
}

NSString* english_numbers(NSString* text) {
    auto units =
        [@"zero one two three four five six seven eight nine ten eleven twelve thirteen "
         @"fourteen fifteen sixteen seventeen eighteen nineteen" componentsSeparatedByString:@" "];
    auto ordinals =
        [@"first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth"
            componentsSeparatedByString:@" "];
    auto tens =
        [@"twenty thirty forty fifty sixty seventy eighty ninety" componentsSeparatedByString:@" "];
    auto s = mapped(text, @"\\b[a-z]+\\b", [&](Match m) -> NSString* {
        auto word = group(text, m).lowercaseString;
        auto k = [units indexOfObject:word];
        if (k != NSNotFound) return @(k).stringValue;
        k = [ordinals indexOfObject:word];
        if (k != NSNotFound) return @(k + 1).stringValue;
        k = [tens indexOfObject:word];
        if (k != NSNotFound) return @((k + 2) * 10).stringValue;
        return word;
    });
    s = sub(s, @"\\b([2-9])0[- ]([1-9])\\b", @"$1$2");
    s = sub(s, @"\\bhalf past (\\d{1,2})\\b", @"$1:30");
    s = sub(s, @"(?<=\\d),(?=\\d{3}\\b)", @"");
    s = sub(s, @"(?<=\\d)\\s*(?:percent\\b|%)", @"%");
    return sub(s, @"\\b(?:minus|negative) (?=\\d)", @"-");
}

using List = std::vector<std::string>;
List quantities(NSString* input) {
    auto s = sub(input, @"(?<!\\d)0(?=[1-9]:\\d\\d)", @"");
    s = mapped(s, @"(?<!\\d)(1[3-9]|2[0-3])(?=:\\d\\d)",
               [&](Match m) { return @(group(s, m).intValue - 12).stringValue; });
    s = sub(s, @"(?<=\\d):00\\b", @"");
    List result;
    for (Match m in all(s, @"-?\\d+(?:[.:/]\\d+)*%?")) result.emplace_back(group(s, m).UTF8String);
    std::sort(result.begin(), result.end());
    return result;
}
} // namespace

Check verify(const std::string& source, const std::string& candidate) {
    @autoreleasepool {
        auto zh = [NSString stringWithUTF8String:source.c_str()];
        auto en = [NSString stringWithUTF8String:candidate.c_str()];
        if (!zh || !en) throw std::invalid_argument("Invalid translation UTF-8");
        auto zh_days = all(zh, @"(?<!大)(?:前天|昨天|今天|明天|后天)(?!性)");
        auto pattern = @"\\b(?:(?:the )?day (?:before yesterday|after tomorrow)|yesterday|today|"
                       @"tomorrow|tonight|this(?= (?:morning|afternoon|evening)\\b))\\b";
        en = repair_day(zh, en, zh_days, all(en, pattern));
        bool retry = false;
        if (zh_days.count) {
            List expected, actual;
            for (Match d in zh_days) expected.emplace_back(day(group(zh, d)).UTF8String);
            for (Match d in all(en, pattern)) actual.emplace_back(day(group(en, d)).UTF8String);
            std::sort(expected.begin(), expected.end());
            std::sort(actual.begin(), actual.end());
            retry = expected != actual;
            // Matching the set of dates is insufficient for "not A, but B".
            auto negated = all(zh, @"(?:不是|并非)(前天|昨天|今天|明天|后天)").firstObject;
            if (negated && zh_days.count > 1) {
                auto relation = [NSString stringWithFormat:@"(?:\\bnot|n['’]t)\\s+(%@)", pattern];
                auto rejected = all(en, relation).firstObject;
                if (!rejected || ![day(group(zh, negated, 1)) isEqual:day(group(en, rejected, 1))])
                    retry = true;
            }
        }
        auto src = chinese_numbers(zh.precomposedStringWithCompatibilityMapping);
        auto tgt = english_numbers(en.precomposedStringWithCompatibilityMapping);
        if (source_period(zh) && source_period(zh) != english_period(tgt)) retry = true;
        auto words =
            sub(zh, @"不得不|不能不|不可不|可不可以|有没有|差不多|不仅|不但|([一-鿿])不\\1", @"");
        if (has(words, @"没[有到去来做带收看听说]|还没|并不|从未|禁止|不["
                       @"必需用许准会能可去来带做要想是行对在得吃喝买卖再]|"
                       @"不喜欢|不同意|不接受|并非|请勿|请别|别[把去来带做说]") &&
            !has(en,
                 @"\\b(no(?!\\.\\s*\\d)|not|never|without|neither|cannot|rather than|instead of|"
                 @"avoid|forbidden|prohibited|unnecessary)\\b|n['’]t\\b"))
            retry = true;
        auto values = quantities(src);
        if (values.empty())
            retry |= has(en, @"\\d");
        else {
            if (values != quantities(tgt)) retry = true;
            if (has(src, @"\\d+(?:点|时|日|号|:\\d\\d)[之以]?前") && !has(tgt, @"\\bbefore\\b"))
                retry = true;
            if (has(src, @"\\d+%的(?:定金|订金|押金|首付|预付款|保证金)") &&
                has(tgt, @"% of (?:the |a |your )?(deposit|down payment|advance payment)\\b"))
                retry = true;
            auto negative = all(src, @"(?:不是|并非)(\\d+(?:\\.\\d+)?%?)").firstObject;
            auto other = all(tgt, @"(?:\\bnot|n['’]t)\\s+(\\d+(?:\\.\\d+)?%?)").firstObject;
            if (negative && (!other || ![group(src, negative, 1) isEqual:group(tgt, other, 1)]))
                retry = true;
            auto from = all(src, @"从(\\d+(?:\\.\\d+)?%?)(?:变成|变为|增加到|降到|升至|到)"
                                 @"(\\d+(?:\\.\\d+)?%?)")
                            .firstObject;
            auto to = all(tgt, @"\\bfrom (\\d+(?:\\.\\d+)?%?) to (\\d+(?:\\.\\d+)?%?)").firstObject;
            if (from && to &&
                (![group(src, from, 1) isEqual:group(tgt, to, 1)] ||
                 ![group(src, from, 2) isEqual:group(tgt, to, 2)]))
                retry = true;
        }
        return {std::string(en.UTF8String), retry};
    }
}
} // namespace voxstreamkit::facts
