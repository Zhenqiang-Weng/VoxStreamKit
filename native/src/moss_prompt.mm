#include "moss_prompt.hpp"
#import <Foundation/Foundation.h>
#include <stdexcept>

namespace voxstreamkit::moss {
namespace {
Tokens numbers(NSArray* row, unsigned max) {
    if (![row isKindOfClass:NSArray.class] || row.count > 1024)
        throw std::runtime_error("Bad MOSS template");
    Tokens ids;
    for (NSNumber* value in row) {
        if (![value isKindOfClass:NSNumber.class] || value.unsignedIntValue >= max)
            throw std::runtime_error("MOSS token out of range");
        ids.push_back(value.intValue);
    }
    return ids;
}
} // namespace

Manifest::Manifest(const std::filesystem::path& path) {
    @autoreleasepool {
        auto bytes = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
        if (!bytes) throw std::runtime_error("Missing MOSS manifest");
        NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil];
        NSDictionary* config = manifest[@"tts_config"];
        NSDictionary* groups = manifest[@"prompt_templates"];
        limit = [manifest[@"generation_defaults"][@"max_new_frames"] intValue];
        if ([config[@"n_vq"] intValue] != 16 || [config[@"audio_pad_token_id"] intValue] != 1024 ||
            [config[@"audio_start_token_id"] intValue] != 6 ||
            [config[@"audio_end_token_id"] intValue] != 7 ||
            [config[@"audio_user_slot_token_id"] intValue] != 8 ||
            [config[@"audio_assistant_slot_token_id"] intValue] != 9 ||
            [config[@"vocab_size"] intValue] != 16384 || limit < 1 || limit > 1024)
            throw std::runtime_error("Expected MOSS-TTS-Nano 100M manifest");
        prefix = numbers(groups[@"user_prompt_prefix_token_ids"], 16384);
        after = numbers(groups[@"user_prompt_after_reference_token_ids"], 16384);
        assistant = numbers(groups[@"assistant_prompt_prefix_token_ids"], 16384);
        for (NSDictionary* record in manifest[@"builtin_voices"]) {
            NSString* name = record[@"voice"];
            if (!([name isEqual:@"Junhao"] || [name isEqual:@"Mei"] || [name isEqual:@"Ava"]))
                continue;
            auto& codes = voices[std::string(name.UTF8String)];
            for (NSArray* row in record[@"prompt_audio_codes"]) {
                auto frame = numbers(row, 1024);
                if (frame.size() != 16 || codes.size() >= 512 * 16)
                    throw std::runtime_error("Invalid voice prompt");
                codes.insert(codes.end(), frame.begin(), frame.end());
            }
        }
    }
}

Tokens Manifest::prompt(const Tokens& text, const std::string& voice) const {
    if (!voices.contains(voice)) throw std::runtime_error("Missing MOSS preset " + voice);
    Tokens rows;
    auto append = [&](int id) {
        rows.push_back(id);
        rows.insert(rows.end(), 16, 1024);
    };
    for (auto id : prefix) append(id);
    append(6);
    auto& codes = voices.at(voice);
    for (std::size_t i = 0; i < codes.size(); i += 16) {
        rows.push_back(8);
        rows.insert(rows.end(), codes.begin() + i, codes.begin() + i + 16);
    }
    append(7);
    for (auto id : after) append(id);
    for (auto id : text) append(id);
    for (auto id : assistant) append(id);
    append(6);
    return rows;
}
} // namespace voxstreamkit::moss
