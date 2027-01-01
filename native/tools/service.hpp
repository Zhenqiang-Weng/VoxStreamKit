#pragma once
#include "voxstreamkit/mlx.hpp"
#include <Foundation/Foundation.h>
#include <civetweb.h>

#include <charconv>
#include <memory>
#include <stdexcept>

namespace voxstreamkit::service {
namespace batch = batching;
using batch::Clock;
using batch::Options;
using std::string;
using std::string_view;
using Path = std::filesystem::path;

struct Settings {
    Path model, web, sample, translation, tts;
    string language = "zh";
    unsigned port = 8000, cache = 128, wired = 0, upload = 32, threads = 1;
    int timeout = 30000;
    bool m4 = false;
    batch::Config config;
    Options options;
};

struct Server {
    Settings settings;
    double startup_ms = 0;
    std::shared_ptr<MlxSchedule> gpu = std::make_shared<MlxSchedule>();
    std::shared_ptr<MlxCounters> counters = std::make_shared<MlxCounters>();
    std::atomic<std::uint64_t> max_send_us{0};
    batch::Scheduler scheduler;
    std::unique_ptr<Translator> translator;
    std::unique_ptr<Synthesizer> speech;
    std::mutex mt_lock, tts_lock;
    std::atomic<unsigned> translating = 0, speaking = 0;
    explicit Server(Settings);
};

inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
inline int integer(string_view s) {
    int result;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), result);
    if (ec != std::errc{} || end != s.data() + s.size())
        throw std::invalid_argument("Expected an integer");
    return result;
}
inline bool boolean(string_view s) {
    if (s == "true" || s == "1" || s == "True" || s == "yes" || s == "on") return true;
    if (s == "false" || s == "0" || s == "False" || s == "no" || s == "off") return false;
    throw std::invalid_argument("Expected a boolean");
}
inline NSString* str(const string& s) {
    auto result =
        [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    if (!result) throw std::runtime_error("Invalid UTF-8");
    return result;
}
inline string json(NSDictionary* message) {
    NSData* data = [NSJSONSerialization dataWithJSONObject:message options:0 error:nil];
    if (!data) throw std::runtime_error("Invalid JSON");
    return {static_cast<const char*>(data.bytes), data.length};
}
inline NSDictionary* parse(string_view s) {
    NSData* data = [NSData dataWithBytes:s.data() length:s.size()];
    id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    return [object isKindOfClass:NSDictionary.class] ? object : nil;
}
inline NSDictionary* error(const string& detail) {
    return @{@"type" : @"error", @"detail" : str(detail)};
}
NSMutableDictionary* format(const Settings&, Options);
NSDictionary* ready(const Settings&, Options);
struct Transcript {
    double duration = 0;
    std::uint64_t segments = 0;
    bool limited = false;
    NSDictionary* update(const batch::Event&);
    NSDictionary* done() const;
};

void websocket(mg_context*, Server&);
int http(mg_connection*, void*);
} // namespace voxstreamkit::service
