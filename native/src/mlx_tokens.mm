#include "mlx_tokens.hpp"
#import <Foundation/Foundation.h>

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace voxstreamkit::asr {
namespace {
NSDictionary* read(const std::filesystem::path& file) {
    auto data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:file.c_str()]];
    if (data) {
        id result = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if ([result isKindOfClass:NSDictionary.class]) return result;
    }
    throw std::runtime_error("Invalid model JSON " + file.string());
}

int lookup(NSDictionary* map, NSString* name) {
    id value = map[name];
    if (![value isKindOfClass:NSNumber.class] || [value intValue] < 0 || [value intValue] >= 151936)
        throw std::runtime_error("Unexpected Qwen3-ASR vocabulary");
    return [value intValue];
}

std::vector<std::string> read_pieces(NSDictionary* vocab, std::size_t size) {
    std::array<int, 512> inverse{};
    inverse.fill(-1);
    int next = 256;
    for (int i = 0; i < 256; ++i) {
        bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        inverse[direct ? i : next++] = i;
    }
    std::vector<std::string> pieces(size);
    for (NSString* key in vocab) {
        auto& token = pieces.at(lookup(vocab, key));
        for (NSUInteger i = 0; i < key.length; ++i) {
            auto u = [key characterAtIndex:i];
            if (u >= inverse.size() || inverse[u] < 0)
                throw std::runtime_error("Invalid byte-level symbol");
            token.push_back(char(inverse[u]));
        }
    }
    return pieces;
}
} // namespace

Vocabulary::Vocabulary(const std::filesystem::path& directory, const std::string& language) {
    @autoreleasepool {
        auto config = read(directory / "config.json");
        NSDictionary* lm = config[@"text_config"];
        if (![config[@"model_type"] isEqual:@"qwen3_asr"] ||
            [lm[@"hidden_size"] intValue] != 1024 || [lm[@"num_hidden_layers"] intValue] != 28 ||
            [lm[@"vocab_size"] intValue] != 151936 || ![lm[@"tie_word_embeddings"] boolValue] ||
            [config[@"audio_config"][@"encoder_layers"] intValue] != 18)
            throw std::runtime_error("Expected VoxStreamKit INT8 Qwen3-ASR 0.6B config");

        auto tokenizer = read(directory / "tokenizer.json");
        NSDictionary* vocab = tokenizer[@"model"][@"vocab"];
        if (![vocab isKindOfClass:NSDictionary.class] ||
            ![tokenizer[@"decoder"][@"type"] isEqual:@"ByteLevel"])
            throw std::runtime_error("Expected byte-level tokenizer");
        NSMutableDictionary* special = [NSMutableDictionary dictionary];
        for (NSDictionary* added in tokenizer[@"added_tokens"])
            special[added[@"content"]] = added[@"id"];

        // Template components are atomic BPE tokens for this checkpoint.
        auto start = lookup(special, @"<|im_start|>");
        auto end = lookup(special, @"<|im_end|>");
        auto newline = lookup(vocab, @"Ċ");
        head = {start,
                lookup(vocab, @"system"),
                newline,
                end,
                newline,
                start,
                lookup(vocab, @"user"),
                newline,
                lookup(special, @"<|audio_start|>")};
        tail = {lookup(special, @"<|audio_end|>"),
                end,
                newline,
                start,
                lookup(vocab, @"assistant"),
                newline,
                lookup(vocab, @"language")};
        if (language == "zh")
            tail.push_back(lookup(vocab, @"ĠChinese"));
        else if (language == "en")
            tail.push_back(lookup(vocab, @"ĠEnglish"));
        else if (language == "ja")
            tail.push_back(lookup(vocab, @"ĠJapanese"));
        else if (language == "yue") {
            tail.push_back(lookup(vocab, @"ĠCanton"));
            tail.push_back(lookup(vocab, @"ese"));
        } else
            throw std::invalid_argument("Expected zh, en, ja, or yue");
        tail.push_back(lookup(special, @"<asr_text>"));
        eos = {end, lookup(special, @"<|endoftext|>")};

        pieces = read_pieces(vocab, 151936);
    }
}

std::size_t lexical_length(const std::string& text) {
    @autoreleasepool {
        auto set = NSCharacterSet.alphanumericCharacterSet;
        auto s = [[NSString alloc] initWithBytes:text.data()
                                          length:text.size()
                                        encoding:NSUTF8StringEncoding];
        std::size_t count = 0;
        for (NSUInteger i = 0; i < s.length; ++i) {
            auto c = [s characterAtIndex:i];
            if (CFStringIsSurrogateHighCharacter(c) && i + 1 < s.length) {
                auto scalar = CFStringGetLongCharacterForSurrogatePair(c, [s characterAtIndex:++i]);
                count += [set longCharacterIsMember:scalar];
            } else
                count += [set characterIsMember:c];
        }
        return count;
    }
}

bool Vocabulary::complete(const Ids& ids, std::size_t count) const {
    unsigned continuation = 0;
    while (count) {
        auto& bytes = pieces.at(ids[--count]);
        for (auto it = bytes.rbegin(); it != bytes.rend(); ++it) {
            auto c = static_cast<unsigned char>(*it);
            if ((c & 0xc0) == 0x80)
                ++continuation;
            else
                return continuation == (c < 128 ? 0u : c < 224 ? 1u : c < 240 ? 2u : 3u);
        }
    }
    return continuation == 0;
}

std::string Vocabulary::decode(const Ids& ids) const {
    std::string bytes;
    for (int token : ids) bytes += pieces.at(token);
    // A streaming prefix may end in the middle of a UTF-8 codepoint.
    std::string out;
    for (std::size_t i = 0; i < bytes.size();) {
        auto c = static_cast<unsigned char>(bytes[i]);
        unsigned n = c < 128 ? 1 : c < 194 || c > 244 ? 0 : c < 224 ? 2 : c < 240 ? 3 : 4;
        if (i + n > bytes.size()) break;
        bool valid = n > 0;
        for (unsigned j = 1; j < n; ++j) valid &= (bytes[i + j] & 0xc0) == 0x80;
        if (n >= 3) {
            auto b = static_cast<unsigned char>(bytes[i + 1]);
            if ((c == 224 && b < 160) || (c == 237 && b > 159) || (c == 240 && b < 144) ||
                (c == 244 && b > 143))
                valid = false;
        }
        if (valid)
            out.append(bytes, i, n);
        else
            out += "\xef\xbf\xbd";
        i += valid ? n : 1;
    }
    return out;
}
} // namespace voxstreamkit::asr

namespace voxstreamkit::asr {
struct Bpe::Impl {
    std::vector<std::string> pieces;
    std::array<int, 256> byte{};
    struct Merge {
        int rank, id;
    };
    std::unordered_map<uint64_t, Merge> table;
    NSArray<NSRegularExpression*>* patterns = nil;

    static std::uint64_t pair(int a, int b) { return (std::uint64_t(a) << 32) | std::uint32_t(b); }

    explicit Impl(const std::filesystem::path& directory) {
        @autoreleasepool {
            auto json = read(directory / "tokenizer.json");
            NSDictionary* model = json[@"model"];
            NSDictionary* vocab = model[@"vocab"];
            if (![model[@"type"] isEqual:@"BPE"] || [vocab count] != 120000 ||
                ![json[@"decoder"][@"type"] isEqual:@"ByteLevel"])
                throw std::runtime_error("Expected HY-MT1.5 tokenizer");
            pieces = read_pieces(vocab, 120000);
            byte.fill(-1);
            for (std::size_t i = 0; i < pieces.size(); ++i)
                if (pieces[i].size() == 1) byte[static_cast<unsigned char>(pieces[i][0])] = int(i);
            // This tokenizer intentionally excludes CR and byte values
            // which cannot occur in UTF-8. It has no unknown-token fallback.

            int rank = 0;
            for (NSArray* rule in model[@"merges"]) {
                auto a = lookup(vocab, rule[0]), b = lookup(vocab, rule[1]);
                auto id = lookup(vocab, [rule[0] stringByAppendingString:rule[1]]);
                table.emplace(pair(a, b), Merge{rank++, id});
            }
            NSMutableArray* regex = [NSMutableArray array];
            for (NSDictionary* entry in json[@"pre_tokenizer"][@"pretokenizers"]) {
                if ([entry[@"type"] isEqual:@"ByteLevel"] && ![entry[@"use_regex"] boolValue])
                    continue;
                if (![entry[@"type"] isEqual:@"Split"] || ![entry[@"behavior"] isEqual:@"Isolated"])
                    throw std::runtime_error("Unsupported pre-tokenizer");
                auto expr =
                    [NSRegularExpression regularExpressionWithPattern:entry[@"pattern"][@"Regex"]
                                                              options:0
                                                                error:nil];
                if (!expr) throw std::runtime_error("Invalid tokenizer pattern");
                [regex addObject:expr];
            }
            patterns = [regex copy];
        }
    }

    void merge(Ids& ids, std::size_t base) const {
        while (ids.size() > base + 1) {
            Merge best{INT_MAX, -1};
            std::size_t index = base;
            for (auto i = base; i + 1 < ids.size(); ++i) {
                auto it = table.find(pair(ids[i], ids[i + 1]));
                if (it != table.end() && it->second.rank < best.rank) {
                    best = it->second;
                    index = i;
                }
            }
            if (best.id < 0) return;
            ids[index] = best.id;
            ids.erase(ids.begin() + index + 1);
        }
    }

    Ids encode(const std::string& input) const {
        @autoreleasepool {
            auto text = [[NSString alloc] initWithBytes:input.data()
                                                 length:input.size()
                                               encoding:NSUTF8StringEncoding];
            if (!text || text.length > 4096)
                throw std::invalid_argument("Invalid translation input");
            NSArray* parts = @[ text ];
            for (NSRegularExpression* expr in patterns) {
                NSMutableArray* next = [NSMutableArray array];
                for (NSString* part in parts) {
                    NSUInteger previous = 0;
                    for (NSTextCheckingResult* match in
                         [expr matchesInString:part options:0 range:NSMakeRange(0, part.length)]) {
                        auto range = match.range;
                        if (range.location > previous)
                            [next addObject:[part substringWithRange:NSMakeRange(previous,
                                                                                 range.location -
                                                                                     previous)]];
                        [next addObject:[part substringWithRange:range]];
                        previous = NSMaxRange(range);
                    }
                    if (previous < part.length) [next addObject:[part substringFromIndex:previous]];
                }
                parts = next;
            }
            Ids ids;
            for (NSString* part in parts) {
                auto data = [part dataUsingEncoding:NSUTF8StringEncoding];
                auto ptr = static_cast<const unsigned char*>(data.bytes);
                auto base = ids.size();
                for (NSUInteger i = 0; i < data.length; ++i)
                    if (int id = byte[ptr[i]]; id >= 0) ids.push_back(id);
                merge(ids, base);
            }
            return ids;
        }
    }
};

Bpe::Bpe(const std::filesystem::path& directory) : impl_(std::make_unique<Impl>(directory)) {}
Bpe::~Bpe() = default;
Ids Bpe::encode(const std::string& text) const {
    return impl_->encode(text);
}
std::string Bpe::decode(const Ids& ids) const {
    std::string decoded;
    for (auto id : ids) decoded += impl_->pieces.at(id);
    @autoreleasepool {
        auto text = [[NSString alloc] initWithBytes:decoded.data()
                                             length:decoded.size()
                                           encoding:NSUTF8StringEncoding];
        if (!text) throw std::runtime_error("Invalid translation encoding");
    }
    return decoded;
}
} // namespace voxstreamkit::asr
