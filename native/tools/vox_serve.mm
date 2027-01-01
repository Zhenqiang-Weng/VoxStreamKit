#include "service.hpp"
#ifdef VOX_MOSS
#include "voxstreamkit/moss.hpp"
#endif

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <mach-o/dyld.h>
#include <signal.h>

namespace voxstreamkit::service {
Server::Server(Settings args)
    : settings(std::move(args)), scheduler(settings.config, [this] {
          return mlx_processor(settings.model, settings.language, settings.m4, settings.config, gpu,
                               counters);
      }) {
    if (!settings.translation.empty())
        translator = mlx_translator(settings.translation, settings.language, gpu);
    if (!settings.tts.empty()) {
#ifdef VOX_MOSS
        speech = moss_synthesizer(settings.tts, settings.threads);
        speech->prepare("en");
#else
        throw std::invalid_argument("Build with VOX_MOSS for speech synthesis");
#endif
    }
}

NSMutableDictionary* format(const Settings& s, Options o) {
    return [@{
        @"language" : str(s.language),
        @"encoding" : @"pcm_s16le",
        @"sample_rate" : @16000,
        @"channels" : @1,
        @"chunk_ms" : @200,
        @"commit_ms" : @1000,
        @"silence_ms" : @(o.silence_ms),
        @"silence_db" : @(o.silence_db),
        @"rollback_tokens" : @4,
        @"draft_tokens" : @8,
        @"preview_cache" : @(!o.fusion_rounds),
        @"fast_rollover" : @YES,
        @"fusion_rounds" : @(o.fusion_rounds),
        @"sentence_guard" : @NO,
        @"zh_numbers" : @NO,
        @"text_alignment" : @"lexical"
    } mutableCopy];
}
NSDictionary* ready(const Settings& s, Options o) {
    auto obj = format(s, o);
    obj[@"type"] = @"ready";
    return obj;
}
NSDictionary* Transcript::update(const batch::Event& e) {
    duration = e.end_ms;
    limited |= e.limited;
    segments += e.final;
    NSMutableDictionary* obj = [@{
        @"type" : e.final ? @"final" : @"partial",
        @"segment" : @(e.segment),
        @"end_ms" : @(duration),
        @"text" : str(e.text),
        @"stable_text" : str(e.stable),
        @"final" : @(e.final),
        @"limit_hit" : @(e.limited),
        @"compute_ms" : e.compute_ms ? (id) @(*e.compute_ms) : (id)[NSNull null]
    } mutableCopy];
    if (e.endpoint) obj[@"endpoint"] = @"silence";
    if (e.idle) obj[@"idle"] = @YES;
    if (e.turn_ms) obj[@"turn_ms"] = @(*e.turn_ms);
    if (e.handoff) {
        auto& h = *e.handoff;
        obj[@"handoff"] = @{
            @"retained_windows" : @2,
            @"dropped_text_tokens" : @(h.dropped),
            @"window_mass" : @[],
            @"reason" : @"fixed",
            @"compute_ms" : @(h.compute_ms),
            @"alignment" : [NSNull null],
            @"prepared_audio" : @(h.prepared)
        };
    }
    return obj;
}
NSDictionary* Transcript::done() const {
    return @{
        @"type" : @"done",
        @"segments" : @(segments),
        @"duration_ms" : @(duration),
        @"limit_hit" : @(limited)
    };
}

namespace {
void usage() {
    std::cout
        << "vox-serve --model INT8_DIR [--m4] [--port 8000] [--mlx-wired-mib 1536]\n"
           "  --max-sessions 8 --max-batch-size 4 --batch-wait-ms 1 --cache-mib 128\n"
           "  --language zh|en|ja|yue --silence-ms 0 --silence-db -48 --fusion-rounds 0|3|4|5\n"
           "  --idle-timeout 30 --max-upload-mib 32 --translation-model DIR\n"
#ifdef VOX_MOSS
           "  --tts-model DIR --tts-threads 1\n"
#endif
           "  --web-dir DIR --sample WAV --trace-latency\n"
           "Listens on 127.0.0.1 only. PCM16LE mono 16 kHz, 200 ms preview, 1000 ms "
           "confirmation.\n";
}

unsigned positive(string_view s, unsigned max, bool zero = false) {
    auto x = integer(s);
    if (x < (zero ? 0 : 1) || unsigned(x) > max) throw std::invalid_argument("Option out of range");
    return unsigned(x);
}
double number(const string& s, double max) {
    std::size_t end;
    double x = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(x) || x < 0 || x > max)
        throw std::invalid_argument("Option out of range");
    return x;
}
Settings arguments(int argc, char** argv) {
    Settings s;
    if (auto* dir = std::getenv("VOXSTREAMKIT_MODEL")) s.model = dir;
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (!_NSGetExecutablePath(path.data(), &size)) {
        auto base = std::filesystem::canonical(path.data()).parent_path().parent_path();
        s.web = base / "share" / "voxstreamkit" / "web";
        s.sample = base / "share" / "voxstreamkit" / "fleurs-cmn.wav";
        if (!std::filesystem::is_directory(s.web) && base.filename() == "build") {
            s.web = base.parent_path() / "src" / "voxstreamkit" / "web";
            s.sample = base.parent_path() / "examples" / "fleurs-cmn.wav";
        }
    }
    bool explicit_batch = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        auto value = [&]() -> string {
            if (++i == argc) throw std::invalid_argument("Value required for " + arg);
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            usage();
            std::exit(0);
        } else if (arg == "--model")
            s.model = value();
        else if (arg == "--language")
            s.language = value();
        else if (arg == "--port")
            s.port = positive(value(), 65535);
        else if (arg == "--host") {
            if (value() != "127.0.0.1") throw std::invalid_argument("Only 127.0.0.1 is supported");
        } else if (arg == "--m4" || arg == "--m4-compact" || arg == "--m4-ring")
            s.m4 = true;
        else if (arg == "--trace-latency")
            s.config.trace = true;
        else if (arg == "--wired-mib" || arg == "--mlx-wired-mib")
            s.wired = positive(value(), 65536, true);
        else if (arg == "--cache-mib")
            s.cache = positive(value(), 8192, true);
        else if (arg == "--max-sessions")
            s.config.max_sessions = positive(value(), 64);
        else if (arg == "--max-batch-size") {
            s.config.max_batch = positive(value(), 64);
            explicit_batch = true;
        } else if (arg == "--batch-wait-ms")
            s.config.wait_ms = number(value(), 100);
        else if (arg == "--max-upload-mib")
            s.upload = positive(value(), 256);
        else if (arg == "--idle-timeout") {
            s.timeout = int(number(value(), 3600) * 1000);
            if (s.timeout < 1) throw std::invalid_argument("Invalid idle timeout");
        } else if (arg == "--silence-ms")
            s.options.silence_ms = integer(value());
        else if (arg == "--silence-db")
            s.options.silence_db = integer(value());
        else if (arg == "--fusion-rounds")
            s.options.fusion_rounds = positive(value(), 5, true);
        else if (arg == "--translation-model")
            s.translation = value();
        else if (arg == "--tts-model")
            s.tts = value();
        else if (arg == "--tts-threads")
            s.threads = positive(value(), 32);
        else if (arg == "--web-dir")
            s.web = value();
        else if (arg == "--sample")
            s.sample = value();
        else
            throw std::invalid_argument("Unknown option " + arg);
    }
    if (!explicit_batch) s.config.max_batch = std::min(s.config.max_sessions, s.config.max_batch);
#ifndef VOX_MOSS
    if (!s.tts.empty()) throw std::invalid_argument("This build does not include local TTS");
#endif
    if (s.model.empty()) throw std::invalid_argument("Provide --model or VOXSTREAMKIT_MODEL");
    s.options.validate();
    return s;
}

int run(int argc, char** argv) {
    auto settings = arguments(argc, argv);
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    signal(SIGPIPE, SIG_IGN);
    auto start = Clock::now();
    configure_mlx(settings.cache, settings.wired);
    Server server(settings);
    server.startup_ms = elapsed(start);
    auto port = "127.0.0.1:" + std::to_string(settings.port);
    auto workers = std::to_string(settings.config.max_sessions + 6);
    auto timeout = std::to_string(settings.timeout);
    const char* options[] = {"listening_ports",
                             port.c_str(),
                             "num_threads",
                             workers.c_str(),
                             "request_timeout_ms",
                             "30000",
                             "websocket_timeout_ms",
                             timeout.c_str(),
                             "tcp_nodelay",
                             "1",
                             "enable_keep_alive",
                             "no",
                             nullptr};
    mg_init_library(MG_FEATURES_WEBSOCKET);
    auto* ctx = mg_start(nullptr, &server, options);
    if (!ctx) throw std::runtime_error("Failed to bind " + port);
    mg_set_request_handler(ctx, "/", http, &server);
    websocket(ctx, server);
    std::cout << "VoxStreamKit ready on http://" << port << " (MLX, "
              << settings.config.max_sessions << " slots, batch " << settings.config.max_batch
              << ")" << std::endl;
    int signum;
    sigwait(&signals, &signum);
    mg_stop(ctx);
    mg_exit_library();
    return 0;
}
} // namespace
} // namespace voxstreamkit::service

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            return voxstreamkit::service::run(argc, argv);
        } catch (const std::exception& e) {
            std::cerr << "vox-serve: " << e.what() << '\n';
            return 1;
        }
    }
}
