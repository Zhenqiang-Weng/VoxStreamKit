#include "service.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

extern "C" int vox_http_abandoned(const mg_connection* conn);

namespace voxstreamkit::service {
namespace {
struct Invalid : std::runtime_error {
    int code;
    Invalid(int code, const string& message) : std::runtime_error(message), code(code) {}
};
struct Gone {};

int respond(mg_connection* c, int status, string_view body,
            const char* content = "application/json", const char* extra = "") {
    auto* reason = mg_get_response_code_text(c, status);
    mg_printf(c,
              "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
              "Connection: close\r\nCache-Control: no-cache\r\n%s\r\n",
              status, reason, content, body.size(), extra);
    if (!body.empty()) mg_write(c, body.data(), body.size());
    return status;
}

void streaming(mg_connection* c, const char* headers) {
    if (mg_printf(c,
                  "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n"
                  "X-Accel-Buffering: no\r\n%s\r\n",
                  headers) <= 0)
        throw Gone{};
}
void send_chunk(mg_connection* c, string_view bytes) {
    if (mg_send_chunk(c, bytes.empty() ? "" : bytes.data(), unsigned(bytes.size())) < 0)
        throw Gone{};
}
void sse(mg_connection* c, NSDictionary* event) {
    string kind = [event[@"type"] UTF8String];
    send_chunk(c, "event: " + kind + "\ndata: " + json(event) + "\n\n");
}

NSDictionary* languages() {
    return @{
        @"zh" : @"中文",
        @"en" : @"英语",
        @"ja" : @"日语",
        @"ko" : @"韩语",
        @"es" : @"西班牙语",
        @"de" : @"德语",
        @"fr" : @"法语"
    };
}
NSDictionary* targets(const Server& server) {
    if (!server.translator) return @{};
    NSMutableDictionary* list = [languages() mutableCopy];
    [list removeObjectForKey:str(server.settings.language)];
    return list;
}
NSDictionary* histogram(const std::vector<std::uint64_t>& values) {
    auto result = [NSMutableDictionary dictionary];
    for (std::size_t i = 1; i < values.size(); ++i)
        if (values[i]) result[str(std::to_string(i))] = @(values[i]);
    return result;
}
NSDictionary* health(Server& server) {
    auto& s = server.settings;
    auto m = server.scheduler.metrics();
    if (m.stopped) throw Invalid(503, "Scheduler stopped");
    auto obj = format(s, s.options);
    auto memory = mlx_memory();
    [obj addEntriesFromDictionary:@{
        @"status" : @"ok",
        @"backend" : s.m4 ? @"native/mlx/metal/int8+m4-fused+tiles+compact"
                          : @"native/mlx/metal/int8",
        @"max_upload_bytes" : @(s.upload * 1024 * 1024),
        @"mlx_prepacked" : @YES,
        @"mlx_wired_mib" : @(s.wired),
        @"mlx_active_bytes" : @(memory.active),
        @"mlx_cache_bytes" : @(memory.cached),
        @"mlx_peak_bytes" : @(memory.peak),
        @"mlx_cache_limit_mib" : @(s.cache),
        @"translation_targets" : targets(server),
        @"m4_translation" : @NO,
        @"experimental_mt_scheduling" : @NO,
        @"translation_priority" : [NSNull null],
        @"active_sessions" : @(m.active),
        @"startup_ms" : @(server.startup_ms),
        @"prewarmed_slots" : @(std::min(4u, s.config.max_batch)),
        @"max_sessions" : @(s.config.max_sessions),
        @"max_batch_size" : @(s.config.max_batch),
        @"batch_wait_ms" : @(s.config.wait_ms),
        @"forward_batches" : histogram(m.forward),
        @"encoder_batches" : histogram(m.encoder),
        @"mixed_prefill_decode_batches" : @(m.mixed),
        @"priority_steps" : @(m.priority_steps),
        @"deferred_preparations" : @(m.deferred),
        @"deadline_preparations" : @(m.deadline_preparations),
        @"protected_decode_steps" : @(m.protected_steps),
        @"prepared_audio_tokens" : @(m.prepared),
        @"foreground_audio_tokens" : @(m.replayed),
        @"preparation_failures" : @(m.preparation_failures),
        @"latency_guard" : @(s.config.protect_decode),
        @"guard_policy" : @"adaptive",
        @"trace_latency" : @(s.config.trace),
        @"m4_vector_batches" : @(server.counters->vectors.load()),
        @"m4_tiled_batches" : @(server.counters->tiles.load()),
        @"m4_ring_tiled" : @(server.counters->tiled_attention.load()),
        @"m4_ring_wrapped" : @(server.counters->wrapped.load()),
        @"m4_ring_grows" : @(server.counters->grows.load()),
        @"long_mixed_batches" : @(m.long_mixed),
        @"max_ws_send_ms" : @(server.max_send_us.load() / 1000.),
        @"m4_experimental" : @NO,
        @"m4_ring" : @(s.m4),
        @"opened_sessions" : @(m.opened),
        @"pool_reuses" : @(m.reused),
        @"pool_slots_used" : @(m.opened - m.reused),
        @"failed_requests" : @(m.failures),
        @"asr_model_instances" : @1,
        @"tts" : [NSNull null]
    }];
    if (server.speech) {
        auto voices = [NSMutableArray array];
        for (auto& voice : server.speech->voices()) [voices addObject:str(voice)];
        obj[@"tts"] = @{
            @"backend" : @"native/moss",
            @"encoding" : @"pcm_s16le",
            @"sample_rate" : @48000,
            @"channels" : @1,
            @"voices" : voices,
            @"active" : @(server.speaking.load()),
            @"capacity" : @(s.config.max_sessions),
            @"low_memory" : @NO,
            @"follow_voice" : @NO
        };
    }
    return obj;
}

int demo(mg_connection* c, const Settings& s, string_view path) {
    Path file;
    const char* mime = "text/html; charset=utf-8";
    if (path == "/" || path == "/demo")
        file = s.web / "index.html";
    else if (path == "/demo/" || path == "/demo/index.html")
        return respond(c, 307, "", "text/plain", "Location: ../\r\n");
    else if (path == "/demo/sample.wav") {
        file = s.sample;
        mime = "audio/wav";
    } else {
        // Never let the embedded HTTP library map arbitrary local paths.
        static constexpr std::array<string_view, 13> assets{
            "app.mjs",     "audio-plugins.mjs", "audio.mjs",       "capture.js", "capture.mjs",
            "devices.mjs", "session.mjs",       "sound-panel.mjs", "speech.mjs", "style.css",
            "tempo.mjs",   "translation.mjs",   "visuals.mjs"};
        if (!path.starts_with("/demo/") ||
            std::find(assets.begin(), assets.end(), path.substr(6)) == assets.end())
            throw Invalid(404, "Not found");
        file = s.web / path.substr(6);
        mime = path.ends_with(".css") ? "text/css" : "text/javascript";
    }
    std::ifstream in(file, std::ios::binary);
    if (!in) throw Invalid(404, "Asset unavailable");
    string contents{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return respond(c, 200, contents, mime);
}

struct Form {
    std::size_t limit;
    bool large = false, invalid = false, have_file = false;
    string file, stream, fusion;
    string* current = nullptr;

    static int found(const char* raw, const char*, char*, std::size_t, void* data) {
        auto& f = *static_cast<Form*>(data);
        string_view name = raw;
        if (name == "file") {
            if (f.have_file) {
                f.invalid = true;
                return MG_FORM_FIELD_STORAGE_ABORT;
            }
            f.have_file = true;
            f.current = &f.file;
        } else if (name == "stream")
            f.current = &f.stream;
        else if (name == "fusion_rounds")
            f.current = &f.fusion;
        else
            return MG_FORM_FIELD_STORAGE_SKIP;
        return MG_FORM_FIELD_STORAGE_GET;
    }
    static int get(const char*, const char* bytes, std::size_t n, void* data) {
        auto& f = *static_cast<Form*>(data);
        if (!f.current || f.current->size() + n > (f.current == &f.file ? f.limit : 32)) {
            f.large = true;
            return MG_FORM_FIELD_HANDLE_ABORT;
        }
        try {
            f.current->append(bytes, n);
        } catch (...) {
            f.large = true;
            return MG_FORM_FIELD_HANDLE_ABORT;
        }
        return MG_FORM_FIELD_HANDLE_GET;
    }
};

template <class T> T little_endian(string_view bytes, std::size_t start) {
    static_assert(std::endian::native == std::endian::little);
    T result{};
    if (start + sizeof(T) > bytes.size()) throw Invalid(422, "Truncated WAV");
    std::memcpy(&result, bytes.data() + start, sizeof result);
    return result;
}

std::string_view wave(string_view bytes, std::size_t limit) {
    if (bytes.size() < 12 || bytes.substr(0, 4) != "RIFF" || bytes.substr(8, 4) != "WAVE")
        throw Invalid(422, "Invalid PCM WAV");
    auto end =
        std::min<std::size_t>(bytes.size(), std::size_t(little_endian<uint32_t>(bytes, 4)) + 8);
    bool fmt = false;
    for (std::size_t pos = 12; pos + 8 <= end;) {
        auto id = bytes.substr(pos, 4);
        std::size_t size = little_endian<uint32_t>(bytes, pos + 4);
        pos += 8;
        if (id == "data" && size > limit) throw Invalid(413, "Audio too large");
        if (pos + size > end) throw Invalid(422, "Empty or truncated WAV");
        if (id == "fmt ") {
            if (size < 16 || little_endian<uint16_t>(bytes, pos) != 1 ||
                little_endian<uint16_t>(bytes, pos + 2) != 1 ||
                little_endian<uint32_t>(bytes, pos + 4) != 16000 ||
                little_endian<uint16_t>(bytes, pos + 12) != 2 ||
                little_endian<uint16_t>(bytes, pos + 14) != 16)
                throw Invalid(422, "Expected mono 16 kHz PCM16 WAV");
            fmt = true;
        } else if (id == "data") {
            if (!fmt || !size || size % 2) throw Invalid(422, "Empty or truncated WAV");
            return bytes.substr(pos, size);
        }
        pos += size + size % 2;
    }
    throw Invalid(422, "Invalid PCM WAV");
}

int transcribe(mg_connection* c, Server& server) {
    Form form{server.settings.upload * 1024u * 1024u};
    auto* type = mg_get_header(c, "Content-Type");
    if (!type || !string_view(type).starts_with("multipart/form-data"))
        throw Invalid(422, "Expected a WAV upload");
    mg_form_data_handler handlers{Form::found, Form::get, nullptr, &form};
    int fields = mg_handle_form_request(c, &handlers);
    if (form.large) throw Invalid(413, "Audio too large");
    if (fields < 1 || !form.have_file || form.invalid) throw Invalid(422, "Expected one WAV file");
    auto opts = server.settings.options;
    bool stream = !form.stream.empty() && boolean(form.stream);
    if (!form.fusion.empty()) opts.fusion_rounds = integer(form.fusion);
    auto session = server.scheduler.open(opts);
    if (!session) throw Invalid(503, "No free ASR session");
    auto pcm = wave(form.file, form.limit);
    auto start = Clock::now();
    Transcript transcript;
    string text;
    if (stream)
        streaming(c, "Content-Type: text/event-stream; charset=utf-8\r\n"
                     "Cache-Control: no-cache, no-transform\r\n");
    try {
        if (stream) sse(c, ready(server.settings, opts));
        for (;;) {
            @autoreleasepool {
                if (!stream && vox_http_abandoned(c)) throw Gone{};
                auto count = std::min(pcm.size() / 2, batch::samples);
                std::vector<std::int16_t> frame(count);
                if (count) std::memcpy(frame.data(), pcm.data(), count * 2);
                pcm.remove_prefix(count * 2);
                if (!session->submit({std::move(frame), count < batch::samples}))
                    throw std::runtime_error("Session stopped");
                auto reply = session->receive();
                if (!reply || !reply->error.empty()) throw std::runtime_error("Recognition failed");
                for (auto& e : reply->events) {
                    auto obj = transcript.update(e);
                    if (stream)
                        sse(c, obj);
                    else if (e.final)
                        text += e.text;
                }
                if (reply->done) break;
            }
        }
        if (!stream)
            return respond(c, 200, json(@{
                               @"text" : str(text),
                               @"segments" : @(transcript.segments),
                               @"duration_ms" : @(transcript.duration),
                               @"elapsed_ms" : @(elapsed(start)),
                               @"limit_hit" : @(transcript.limited)
                           }));
        sse(c, transcript.done());
    } catch (const std::exception&) {
        if (!stream) throw;
        sse(c, error("Recognition failed"));
    }
    send_chunk(c, {});
    return 200;
}

struct Admission {
    std::atomic<unsigned>& active;
    Admission(std::atomic<unsigned>& n, unsigned max) : active(n) {
        if (active.fetch_add(1) >= max) {
            --active;
            throw Invalid(503, "Queue full");
        }
    }
    ~Admission() { --active; }
};
NSString* field(NSDictionary* obj, NSString* key, NSUInteger limit, bool optional = false) {
    id value = obj[key];
    if (optional && (!value || value == [NSNull null])) return @"";
    if (![value isKindOfClass:NSString.class]) throw Invalid(422, "Expected text field");
    NSString* text =
        [value stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (text.length > limit || (!optional && !text.length) || [text containsString:@"\0"])
        throw Invalid(422, "Invalid text field");
    return text;
}
int translate(mg_connection* c, Server& server, NSDictionary* request) {
    if (!server.translator) throw Invalid(503, "Translation disabled");
    auto text = field(request, @"text", 120), target = field(request, @"target_language", 8);
    if (!targets(server)[target]) throw Invalid(422, "Unsupported target language");
    if ([text containsString:@"<｜"]) throw Invalid(422, "Expected plain text");
    // A draft is a speculative optimization hint. Native greedy decoding
    // always verifies the complete target against the current source.
    field(request, @"draft", 768, true);
    unsigned budget = 0;
    if (id b = request[@"speech_budget"]; b && b != [NSNull null]) {
        if (![b isKindOfClass:NSNumber.class] || [b doubleValue] != [b intValue] ||
            [b intValue] < 4 || [b intValue] > 96)
            throw Invalid(422, "Invalid speech budget");
        budget = [b intValue];
    }
    std::optional<Context> context;
    if (id obj = request[@"context"]; obj && obj != [NSNull null]) {
        if (![obj isKindOfClass:NSDictionary.class]) throw Invalid(422, "Expected context pair");
        auto source = field(obj, @"text", 120), translation = field(obj, @"translation", 384);
        for (NSString* line in @[ source, translation ])
            if ([line containsString:@"<｜"] ||
                [line rangeOfCharacterFromSet:[NSCharacterSet newlineCharacterSet]].location !=
                    NSNotFound)
                throw Invalid(422, "Expected a single plain-text context pair");
        context = Context{source.UTF8String, translation.UTF8String};
    }
    Admission slot(server.translating, server.settings.config.max_sessions);
    auto start = Clock::now();
    std::unique_lock lock(server.mt_lock);
    auto result =
        server.translator->translate_spoken(text.UTF8String, target.UTF8String, context, budget);
    lock.unlock();
    return respond(c, 200, json(@{
                       @"text" : str(result),
                       @"target_language" : target,
                       @"elapsed_ms" : @(elapsed(start))
                   }));
}
int speak(mg_connection* c, Server& server, NSDictionary* request) {
    if (!server.speech) throw Invalid(503, "Speech synthesis disabled");
    auto text = field(request, @"text", 768), lang = field(request, @"language", 8);
    auto voice = field(request, @"voice", 64, true);
    if (!languages()[lang]) throw Invalid(422, "Unsupported language");
    if (request[@"playback_id"] && request[@"playback_id"] != [NSNull null])
        field(request, @"playback_id", 64);
    if (voice.length) {
        auto list = server.speech->voices();
        if (std::find(list.begin(), list.end(), voice.UTF8String) == list.end())
            throw Invalid(422, "Unknown voice");
    }
    Admission slot(server.speaking, server.settings.config.max_sessions);
    std::lock_guard lock(server.tts_lock);
    streaming(c, "Content-Type: application/octet-stream\r\nX-Audio-Encoding: pcm_s16le\r\n"
                 "X-Sample-Rate: 48000\r\nX-Channels: 1\r\nX-Voice-Source: configured\r\n"
                 "Cache-Control: no-store\r\n");
    try {
        server.speech->synthesize_voice(
            text.UTF8String, lang.UTF8String, voice.UTF8String, [&](std::span<const float> audio) {
                if (audio.empty()) return;
                std::vector<std::int16_t> pcm;
                pcm.reserve(audio.size());
                for (auto x : audio) pcm.push_back(std::lrint(std::clamp(x, -1.f, 1.f) * 32767.f));
                send_chunk(c, {reinterpret_cast<const char*>(pcm.data()), pcm.size() * 2});
            });
        send_chunk(c, {});
    } catch (const std::exception& ex) {
        // Do not send a successful chunked EOF after a failed PCM stream.
        std::cerr << "Synthesis failed: " << ex.what() << '\n';
    }
    return 200;
}

int route(mg_connection* c, Server& server) {
    auto* req = mg_get_request_info(c);
    string_view path = req->local_uri, method = req->request_method;
    if (method == "GET") {
        if (path == "/health") return respond(c, 200, json(health(server)));
        return demo(c, server.settings, path);
    }
    if (method != "POST") throw Invalid(405, "Method not allowed");
    auto length = req->content_length;
    if (length < 0 || !mg_get_header(c, "Content-Length"))
        throw Invalid(411, "Content-Length required");
    if (path == "/v1/audio/transcriptions") {
        if (length > server.settings.upload * 1024u * 1024u + 65536)
            throw Invalid(413, "Upload too large");
        return transcribe(c, server);
    }
    if (path != "/v1/text/translations" && path != "/v1/audio/speech")
        throw Invalid(404, "Not found");
    if (length > 4096) throw Invalid(413, "Upload too large");
    string body(std::size_t(length), '\0');
    std::size_t offset = 0;
    while (offset < body.size()) {
        auto n = mg_read(c, body.data() + offset, body.size() - offset);
        if (n <= 0) throw Invalid(422, "Truncated request");
        offset += n;
    }
    auto obj = parse(body);
    if (!obj) throw Invalid(422, "Expected JSON object");
    return path == "/v1/text/translations" ? translate(c, server, obj) : speak(c, server, obj);
}
} // namespace

int http(mg_connection* c, void* context) {
    @autoreleasepool {
        try {
            return route(c, *static_cast<Server*>(context));
        } catch (const Gone&) {
            return 499;
        } catch (const Invalid& e) {
            return respond(c, e.code, json(@{@"detail" : str(e.what())}), "application/json",
                           e.code == 503 ? "Retry-After: 1\r\n" : "");
        } catch (const std::invalid_argument& e) {
            return respond(c, 422, json(@{@"detail" : str(e.what())}));
        } catch (const std::exception& e) {
            std::cerr << "Request failed: " << e.what() << '\n';
            return respond(c, 503, json(@{@"detail" : @"Inference failed"}));
        }
    }
}
} // namespace voxstreamkit::service
