#include "service.hpp"

#include <cstring>
#include <mach/mach_time.h>
#include <thread>

namespace voxstreamkit::service {
namespace {
constexpr auto path = "/v1/audio/stream";
constexpr std::size_t max_frame = 32000;

// Python uses mach_absolute_time on macOS. Convert only at the wire
// boundary so trace timestamps and the client share the same epoch.
NSDictionary* timing(const batch::Timing& tr, double handoff) {
    static const double tick = [] {
        mach_timebase_info_data_t info;
        mach_timebase_info(&info);
        return double(info.numer) / info.denom / 1e9;
    }();
    auto now = Clock::now();
    auto sending = mach_absolute_time() * tick;
    auto ms = [](Clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    };
    return @{
        @"received_s" : @(sending - ms(now - tr.received) / 1000.),
        @"sending_s" : @(sending),
        @"backlog_ms" : @(ms(tr.submitted - tr.received)),
        @"dispatch_ms" : @(ms(tr.started - tr.submitted)),
        @"requeue_ms" : @(tr.requeue_ms),
        @"peer_kv_ms" : @0,
        @"kv_ms" : @0,
        @"handoff_ms" : @(handoff),
        @"prefill_ms" : @(tr.prefill_ms - handoff),
        @"prefill_rows" : @(tr.prefill_rows),
        @"estimated_rows" : @(tr.estimated_rows),
        @"largest_mixed_rows" : @(tr.largest_mixed_rows),
        @"decode_ms" : @(tr.decode_ms),
        @"publish_ms" : @(ms(now - tr.finished)),
        @"background_kv_ms" : @(tr.background_ms),
        @"dispatch_in_kv_ms" : @(tr.blocked_ms),
        @"worker_cpu_ms" : @(tr.worker_cpu_ms),
        @"mixed_decode_ms" : @(tr.mixed_ms),
        @"long_mixed_decode_ms" : @(tr.long_mixed_ms),
        @"rebuilt_tokens" : @0,
        @"continuations" : @(tr.continuations),
        @"mixed_steps" : @(tr.mixed),
        @"long_mixed_steps" : @(tr.long_mixed)
    };
}

Options parameters(mg_connection* conn, Options opts) {
    auto* request = mg_get_request_info(conn);
    if (string_view(request->local_uri) != path) throw std::invalid_argument("Unknown endpoint");
    auto* params = request->query_string;
    if (!params) return opts;
    auto get = [&](const char* key, auto setter) {
        char value[64];
        int size = mg_get_var(params, std::strlen(params), key, value, sizeof value);
        if (size == -1) return;
        if (size <= 0) throw std::invalid_argument("Invalid query parameter");
        setter(string_view(value, size));
    };
    get("silence_ms", [&](auto s) { opts.silence_ms = integer(s); });
    get("silence_db", [&](auto s) { opts.silence_db = integer(s); });
    get("fusion_rounds", [&](auto s) { opts.fusion_rounds = integer(s); });
    get("follow_voice", [](auto s) {
        if (boolean(s)) throw std::invalid_argument("Speaker following disabled");
    });
    opts.validate();
    return opts;
}

bool write(mg_connection* c, NSDictionary* obj) {
    auto s = json(obj);
    return mg_websocket_write(c, MG_WEBSOCKET_OPCODE_TEXT, s.data(), s.size()) > 0;
}
void close_frame(mg_connection* c, int code) {
    char payload[2]{char(code >> 8), char(code & 255)};
    mg_websocket_write(c, MG_WEBSOCKET_OPCODE_CONNECTION_CLOSE, payload, sizeof payload);
}

class Socket {
    mg_connection* conn;
    Server& server;
    std::unique_ptr<batch::Stream> stream;
    std::thread writer;
    std::mutex output;
    bool ended = false;
    // These fields belong exclusively to the CivetWeb reader.
    bool finishing = false;
    string audio, fragments;
    int opcode = 0;

    void stop(int code, NSDictionary* terminal = nil) {
        stream->cancel();
        std::lock_guard lock(output);
        if (ended) return;
        ended = true;
        if (terminal) write(conn, terminal);
        close_frame(conn, code);
    }

    void drain() {
        Transcript transcript;
        while (auto reply = stream->receive()) {
            @autoreleasepool {
                if (!reply->error.empty()) return stop(1011, error(reply->error));
                double handoff = 0;
                for (auto& e : reply->events) {
                    if (e.handoff) handoff = e.handoff->compute_ms;
                    auto obj = transcript.update(e);
                    std::lock_guard lock(output);
                    if (ended) return;
                    if (reply->timing && e.compute_ms) {
                        NSMutableDictionary* traced = [obj mutableCopy];
                        traced[@"replayed_audio"] = @(e.replayed_audio);
                        traced[@"retry_tokens"] = @(e.retry_tokens);
                        traced[@"retry_accepted"] = @(e.retry_accepted);
                        traced[@"timing"] = timing(*reply->timing, handoff);
                        obj = traced;
                    }
                    auto then = Clock::now();
                    if (!write(conn, obj)) {
                        ended = true;
                        stream->cancel();
                        return;
                    }
                    if (reply->timing) {
                        auto us = std::uint64_t(elapsed(then) * 1000);
                        auto& high = server.max_send_us;
                        auto prev = high.load();
                        while (prev < us && !high.compare_exchange_weak(prev, us)) {
                        }
                    }
                }
                if (reply->done) return stop(1000, transcript.done());
            }
        }
    }
    bool send_audio(string_view data, bool final, Clock::time_point received) {
        std::vector<std::int16_t> samples(data.size() / 2);
        if (!samples.empty()) std::memcpy(samples.data(), data.data(), data.size());
        return stream->submit({std::move(samples), final, received});
    }

    bool message(int kind, string_view data) {
        auto received = Clock::now();
        if (kind == MG_WEBSOCKET_OPCODE_BINARY) {
            if (finishing) throw std::invalid_argument("Audio after finish");
            if (data.empty() || data.size() > max_frame)
                throw std::invalid_argument("Send 1 to 32000 bytes of PCM per binary message");
            audio.append(data);
            constexpr auto bytes = batch::samples * 2;
            std::size_t offset = 0;
            while (audio.size() - offset >= bytes) {
                if (!send_audio(string_view(audio).substr(offset, bytes), false, received))
                    return false;
                offset += bytes;
            }
            audio.erase(0, offset);
            return true;
        }
        auto control = parse(data);
        if (!control) throw std::invalid_argument("Expected JSON control message");
        if ([control isEqual:@{@"type" : @"cancel"}]) {
            stop(1000, @{@"type" : @"cancelled"});
            return false;
        }
        if (finishing || ![control isEqual:@{@"type" : @"finish"}])
            throw std::invalid_argument("Expected finish or cancel");
        if (audio.size() % 2) throw std::invalid_argument("Incomplete PCM16 sample");
        finishing = true;
        return send_audio(audio, true, received);
    }

public:
    Socket(mg_connection* c, Server& owner, std::unique_ptr<batch::Stream> s)
        : conn(c), server(owner), stream(std::move(s)) {
        audio.reserve(max_frame + batch::samples * 2);
    }
    void start() {
        writer = std::thread([this] {
            @autoreleasepool {
                try {
                    drain();
                } catch (const std::exception&) {
                    stop(1011, error("Recognition failed"));
                }
            }
        });
    }
    ~Socket() {
        stream->cancel();
        if (writer.joinable()) writer.join();
    }

    int read(int bits, string_view bytes) {
        try {
            if (bits == -1) {
                if (finishing) {
                    std::lock_guard lock(output);
                    return !ended;
                }
                throw std::invalid_argument("Idle timeout");
            }
            if (bits == -2)
                throw std::invalid_argument("Send 1 to 32000 bytes of PCM per binary message");
            int kind = bits & 15;
            if (kind == MG_WEBSOCKET_OPCODE_CONNECTION_CLOSE) {
                stop(1000);
                return 0;
            }
            if (kind == MG_WEBSOCKET_OPCODE_PING) {
                mg_websocket_write(conn, MG_WEBSOCKET_OPCODE_PONG, bytes.data(), bytes.size());
                return 1;
            }
            if (kind == MG_WEBSOCKET_OPCODE_PONG) return 1;
            if ((bits & 0x70) || kind > 2 || ((kind == 0) != (opcode != 0)))
                throw std::invalid_argument("Invalid WebSocket fragment");
            if (kind) opcode = kind;
            if (fragments.size() + bytes.size() > max_frame)
                throw std::invalid_argument("Send 1 to 32000 bytes of PCM per binary message");
            if (!(bits & 128)) {
                fragments.append(bytes);
                return 1;
            }
            if (!fragments.empty()) {
                fragments.append(bytes);
                bytes = fragments;
            }
            bool keep = message(opcode, bytes);
            opcode = 0;
            fragments.clear();
            return keep;
        } catch (const std::invalid_argument& ex) {
            stop(1008, error(ex.what()));
        } catch (const std::exception&) {
            stop(1011, error("Recognition failed"));
        }
        return 0;
    }
};

void connect(mg_connection* conn, void* context) {
    @autoreleasepool {
        auto& service = *static_cast<Server*>(context);
        try {
            auto opts = parameters(conn, service.settings.options);
            auto stream = service.scheduler.open(opts);
            if (!stream) {
                write(conn, error("No free ASR session"));
                close_frame(conn, 1013);
                return;
            }
            if (!write(conn, ready(service.settings, opts))) return;
            auto socket = std::make_unique<Socket>(conn, service, std::move(stream));
            socket->start();
            mg_set_user_connection_data(conn, socket.release());
        } catch (const std::invalid_argument& e) {
            write(conn, error(e.what()));
            close_frame(conn, 1008);
        } catch (const std::exception&) {
            write(conn, error("Recognition failed"));
            close_frame(conn, 1011);
        }
    }
}

int data(mg_connection* conn, int bits, char* bytes, std::size_t size, void*) {
    @autoreleasepool {
        auto* s = static_cast<Socket*>(mg_get_user_connection_data(conn));
        if (!s) return 0;
        return s->read(bits, {bytes ? bytes : "", size});
    }
}
void disconnect(const mg_connection* conn, void*) {
    auto* s = static_cast<Socket*>(mg_get_user_connection_data(conn));
    mg_set_user_connection_data(conn, nullptr);
    delete s;
}
} // namespace

void websocket(mg_context* ctx, Server& service) {
    mg_set_websocket_handler(ctx, path, nullptr, connect, data, disconnect, &service);
}
} // namespace voxstreamkit::service
