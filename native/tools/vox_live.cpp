#include "voxstreamkit/apple.hpp"
#include "voxstreamkit/device.hpp"
#ifdef VOX_MLX
#include "voxstreamkit/mlx.hpp"
#endif
#include "wave.hpp"
#ifdef VOX_MOSS
#include "voxstreamkit/moss.hpp"
#endif

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/resource.h>

using namespace voxstreamkit;
using namespace std::chrono_literals;

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

std::string quote(std::string_view s) {
    std::string out = "\"";
    static constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '\\' || c == '"') out += '\\';
            out += c;
        }
    }
    out += '"';
    return out;
}

unsigned parse_number(std::string_view value) {
    unsigned n = 0;
    auto end = value.data() + value.size();
    auto [p, error] = std::from_chars(value.data(), end, n);
    if (error != std::errc{} || p != end) throw std::invalid_argument("Expected unsigned number");
    return n;
}

struct Options {
    SessionOptions session;
    unsigned port = 8000, seconds = 0, wired = 0;
    std::vector<std::string> input, output, reference;
    std::string model, language, translation_model, speech_model;
    bool mic = false, speak = false, agc = true, m4 = false, simulate = false;
    Options(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string_view flag = argv[i];
            auto value = [&] {
                if (++i == argc)
                    throw std::invalid_argument("Missing value for " + std::string(flag));
                return argv[i];
            };
            if (flag == "--input")
                input.emplace_back(value());
            else if (flag == "--reference")
                reference.emplace_back(value());
            else if (flag == "--output")
                output.emplace_back(value());
            else if (flag == "--target")
                session.target = value();
#ifdef VOX_MOSS
            else if (flag == "--tts-model")
                speech_model = value();
#endif
#ifdef VOX_MLX
            else if (flag == "--model")
                model = value();
            else if (flag == "--translation-model")
                translation_model = value();
            else if (flag == "--language")
                language = value();
            else if (flag == "--wired-mib")
                wired = parse_number(value());
            else if (flag == "--m4")
                m4 = true;
#endif
            else if (flag == "--port")
                port = parse_number(value());
            else if (flag == "--seconds")
                seconds = parse_number(value());
            else if (flag == "--silence-ms")
                session.silence_ms = parse_number(value());
            else if (flag == "--forecast-ms")
                session.forecast_after_ms = parse_number(value());
            else if (flag == "--clause-chars")
                session.clause_chars = parse_number(value());
            else if (flag == "--mic")
                mic = true;
            else if (flag == "--speak")
                speak = true;
            else if (flag == "--simulate-playback")
                simulate = true;
            else if (flag == "--final-only")
                session.incremental = false;
            else if (flag == "--no-agc")
                agc = false;
            else
                throw std::invalid_argument("Unknown flag " + std::string(flag));
        }
        if ((!language.empty() || wired || m4) && model.empty())
            throw std::invalid_argument("--language, --m4 and --wired-mib need --model");
        if (!translation_model.empty() && (model.empty() || session.target.empty()))
            throw std::invalid_argument("--translation-model needs --model and --target");
        if (!speech_model.empty() && !speak && !simulate && output.empty())
            throw std::invalid_argument(
                "--tts-model needs --output, --speak or --simulate-playback");
        if ((!reference.empty() && reference.size() != input.size()) ||
            (!output.empty() && output.size() != count()))
            throw std::invalid_argument(
                "Provide one reference/output per input, or omit that track");
        if (mic != input.empty() || mic != (seconds > 0) || seconds > 86400 ||
            (mic && !reference.empty()) || (!mic && (speak || !agc)) || (simulate && mic) ||
            ((speak || simulate || !output.empty()) && session.target.empty()))
            throw std::invalid_argument(
                "Expected either --input WAV or --mic --seconds N. "
                "Playback needs --mic and --target. WAV export needs --target.");
    }
    std::size_t count() const { return mic ? 1 : input.size(); }
};

void probe() {
    auto route = apple_route();
    std::cout << std::boolalpha << "{\"input\":" << quote(route.input)
              << ",\"output\":" << quote(route.output)
              << ",\"virtual_input\":" << route.virtual_input
              << ",\"voice_processing_io\":" << route.voice_unit << "}\n";
}

// Only weights and immutable prompt caches are reused between files. A new
// Conversation owns its audio clock, echo path, session, queues and output.
struct Models {
    std::unique_ptr<Recognizer> asr;
    std::unique_ptr<Translator> mt;
    std::unique_ptr<Synthesizer> tts;
    void load([[maybe_unused]] const Options& opts) {
#ifdef VOX_MOSS
        if (!tts && !opts.speech_model.empty()) tts = moss_synthesizer(opts.speech_model);
#endif
#ifdef VOX_MLX
        if (!asr && !opts.model.empty()) {
            configure_mlx(128, opts.wired);
            auto lane = std::make_shared<MlxSchedule>();
            auto language = opts.language.empty() ? "zh" : opts.language;
            asr = mlx_recognizer(opts.model, language, opts.m4, lane);
            if (!opts.translation_model.empty())
                mt = mlx_translator(opts.translation_model, language, lane);
        }
#endif
    }
};

class Conversation {
    const Options& opts_;
    const std::size_t index_;
    const bool profile_ = std::getenv("VOX_NATIVE_PROFILE") != nullptr;
    AudioPorts ports_;
    std::unique_ptr<DuplexDevice> device_;
    std::optional<WaveInput> input_, reference_;
    std::optional<WaveOutput> output_;
    std::optional<NlmsEcho> echo_;
    Clock::time_point started_;
    std::uint64_t generated_ = 0;
    unsigned finals_ = 0;
    struct Marker {
        std::uint64_t frame, end_ms;
        unsigned segment;
        double confirmed;
    };
    std::mutex output_lock_;
    std::deque<Marker> markers_;
    std::atomic<bool> stop_simulation_{false};
    std::thread simulation_;

    void simulate() {
        // A silent real-time file replay. Exercise the same bounded queue
        // and pre-roll as the audio unit, with a fixed 10 ms callback.
        std::array<float, device_rate / 100> block{};
        auto tick = Clock::now();
        while (!stop_simulation_.load()) {
            auto before = ports_.played();
            auto now = Clock::now();
            auto delivered = ports_.render(block);
            if (delivered) {
                std::lock_guard lock(output_lock_);
                while (!markers_.empty() && markers_.front().frame < before + delivered) {
                    auto m = markers_.front();
                    markers_.pop_front();
                    auto at = Milliseconds(now - started_).count() +
                              (m.frame - before) * 1000. / device_rate;
                    std::cout << "{\"type\":\"simulated_playback\",\"segment\":" << m.segment
                              << ",\"input_index\":" << index_ << ",\"end_ms\":" << m.end_ms
                              << ",\"at_ms\":" << at << ",\"since_final_ms\":" << at - m.confirmed
                              << "}\n"
                              << std::flush;
                }
            }
            tick = std::max(now - 10ms, tick) + 10ms;
            std::this_thread::sleep_until(tick);
        }
    }

    void stop_simulation() {
        stop_simulation_ = true;
        if (simulation_.joinable()) simulation_.join();
    }

    void event(const Event& e) {
        std::lock_guard lock(output_lock_);
        const auto& rec = e.recognition;
        std::ostringstream out;
        out.precision(10);
        auto now = Milliseconds(Clock::now() - started_).count();
        out << "{\"at_ms\":" << now << ",\"input_index\":" << index_ << ",\"end_ms\":" << rec.end_ms
            << ",\"segment\":" << rec.segment;
        if (e.type == Event::Type::recognition) {
            const auto final = rec.type == Recognition::Type::final;
            finals_ += final;
            out << ",\"type\":\"" << (final ? "final" : "partial")
                << "\",\"text\":" << quote(rec.text) << ",\"stable\":" << quote(rec.stable);
            if (rec.compute_ms) out << ",\"compute_ms\":" << *rec.compute_ms;
            if (rec.round_ms) out << ",\"round_ms\":" << *rec.round_ms;
            if (rec.schedule_ms) out << ",\"schedule_ms\":" << *rec.schedule_ms;
            if (profile_) {
                rusage stats{};
                if (getrusage(RUSAGE_SELF, &stats) == 0)
                    out << ",\"pageins\":" << stats.ru_majflt
                        << ",\"resident_peak\":" << stats.ru_maxrss;
#ifdef VOX_MLX
                if (!opts_.model.empty()) {
                    auto memory = mlx_memory();
                    out << ",\"mlx_active\":" << memory.active
                        << ",\"mlx_cached\":" << memory.cached << ",\"mlx_peak\":" << memory.peak;
                }
#endif
            }
            if (rec.limit_hit) out << ",\"limit_hit\":true";
            if (rec.handoff) out << ",\"handoff\":true";
        } else {
            if (opts_.simulate && e.type == Event::Type::first_audio)
                markers_.push_back({generated_, rec.end_ms, rec.segment, now - e.since_final_ms});
            out << ",\"type\":\""
                << (e.type == Event::Type::translation ? "translation" : "first_audio")
                << "\",\"text\":" << quote(e.translation) << ",\"source\":" << quote(rec.text)
                << ",\"since_final_ms\":" << e.since_final_ms
                << ",\"pretranslated\":" << std::boolalpha << e.pretranslated;
            if (e.status == TranslationStatus::repaired) out << ",\"repaired\":true";
            if (e.status == TranslationStatus::retried) out << ",\"retried\":true";
            if (e.status == TranslationStatus::needs_review) out << ",\"needs_review\":true";
        }
        std::cout << out.str() << "}\n" << std::flush;
    }

    void check_device() const {
        if (!device_) return;
        if (auto status = device_->error())
            throw std::runtime_error("Audio callback failed " + std::to_string(status));
        if (ports_.dropped()) throw std::runtime_error("Capture overrun");
    }

    void play(std::span<const float> frames) {
        if (output_) output_->write(frames);
        generated_ += frames.size();
        if (!opts_.speak && !opts_.simulate) return;
        if (frames.empty()) ports_.finish_phrase();
        const auto limit = Clock::now() + 5s;
        while (!frames.empty()) {
            check_device();
            if (auto count = ports_.play(frames))
                frames = frames.subspan(count);
            else if (Clock::now() > limit)
                throw std::runtime_error("Speaker stalled");
            else
                std::this_thread::sleep_for(2ms);
        }
    }

    void replay(Session& session, Capture& capture) {
        std::array<float, device_frames> mic{}, far{};
        while (auto n = input_->read(std::span(mic).first(capture.frames()))) {
            if (reference_ && reference_->read(std::span(far).first(n)) != n)
                throw std::runtime_error("Reference ended early");
            const auto packet =
                capture.process(std::span(mic).first(n), std::span(far).first(reference_ ? n : 0));
            std::this_thread::sleep_until(
                started_ + std::chrono::microseconds(packet.end_sample * 1000000 / speech_rate));
            session.send(packet);
        }
    }

    void record(Session& session, Capture& capture) {
        std::array<float, device_frames> mic{};
        device_->start();
        auto progress = Clock::now();
        for (unsigned i = 0; i < opts_.seconds * (1000 / packet_ms); ++i) {
            while (ports_.captured() < mic.size()) {
                session.check();
                check_device();
                if (Clock::now() - progress > 3s) throw std::runtime_error("Microphone stalled");
                std::this_thread::sleep_for(1ms);
            }
            if (ports_.receive(mic) != mic.size()) throw std::runtime_error("Short capture");
            progress = Clock::now();
            session.send(capture.process(mic));
        }
        ports_.close_input();
        check_device();
        if (!opts_.speak) device_->stop();
    }

public:
    ~Conversation() { stop_simulation(); }
    Conversation(const Options& opts, std::size_t index) : opts_(opts), index_(index) {
        if (opts.mic) {
            auto route = apple_route();
            if (!route.voice_unit || route.input.empty() || route.output.empty())
                throw std::runtime_error("No usable duplex route");
            if (!request_microphone()) throw std::runtime_error("Microphone permission denied");
            device_ = make_apple_voice_device(ports_, opts.agc);
        } else {
            input_.emplace(opts.input.at(index_));
            if (!opts.reference.empty()) {
                reference_.emplace(opts.reference.at(index_));
                if (reference_->rate() != input_->rate() ||
                    reference_->frames() != input_->frames())
                    throw std::runtime_error("Input and reference must align");
                echo_.emplace();
            }
        }
    }

    void run(Models& models) {
        Capture capture(input_ ? input_->rate() : device_rate, echo_ ? &*echo_ : nullptr,
                        opts_.session.silence_ms);
        std::unique_ptr<LocalService> service;
        bool translate = !opts_.session.target.empty();
        bool synthesize = opts_.speak || opts_.simulate || !opts_.output.empty();
        if (opts_.model.empty() || (translate && opts_.translation_model.empty()) ||
            (synthesize && opts_.speech_model.empty()))
            service = local_service(opts_.port);
        started_ = Clock::now();
        models.load(opts_);
        Recognizer& recognizer = models.asr ? *models.asr : *service;
        Translator* translator = models.mt ? models.mt.get() : service.get();
        Synthesizer* voice = models.tts ? models.tts.get() : service.get();
        Session session(
            recognizer, translate ? translator : nullptr, synthesize ? voice : nullptr,
            opts_.session, [&](const Event& e) { event(e); }, [&](auto block) { play(block); });
        if (!opts_.output.empty()) output_.emplace(opts_.output.at(index_), device_rate);
        auto ready = Clock::now();
        const double startup_ms = Milliseconds(ready - started_).count();
        std::cerr << "Session ready in " << startup_ms << " ms\n";
        started_ = ready;
        if (opts_.simulate) simulation_ = std::thread([this] { simulate(); });
        if (input_)
            replay(session, capture);
        else
            record(session, capture);
        session.finish();
        if (output_) output_->finish();
        if (opts_.speak || opts_.simulate) {
            // Wait until the last phrase has crossed the render callback.
            auto limit = Clock::now() + 8s;
            while (ports_.queued()) {
                check_device();
                if (Clock::now() > limit) throw std::runtime_error("Playback did not drain");
                std::this_thread::sleep_for(2ms);
            }
            if (opts_.simulate) stop_simulation();
            if (device_) {
                std::this_thread::sleep_for(100ms);
                device_->stop();
            }
            if (ports_.played() != generated_ || !markers_.empty())
                throw std::runtime_error("Lost audio during playback");
        }
        std::cout.precision(12);
        std::cout << "{\"type\":\"done\",\"finals\":" << finals_ << ",\"startup_ms\":" << startup_ms
                  << ",\"input_index\":" << index_ << ",\"input_ms\":"
                  << (input_ ? input_->frames() * 1000. / input_->rate() : opts_.seconds * 1000.)
                  << ",\"elapsed_ms\":" << Milliseconds(Clock::now() - ready).count()
                  << ",\"synthesized_frames\":" << generated_
                  << ",\"rendered_frames\":" << ports_.played()
                  << ",\"dropped_frames\":" << ports_.dropped()
                  << ",\"underruns\":" << ports_.underruns() << "}\n"
                  << std::flush;
    }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--probe") {
        probe();
        return 0;
    }
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--help")) {
        std::cout
            << "vox-live --probe\n"
               "vox-live (--input MIC.wav [--reference REF.wav] ... | --mic --seconds N "
               "[--no-agc])\n"
               "         [--port 8000] [--target en [--output NEW.wav] [--speak]]\n"
               "         [--simulate-playback]\n"
               "         [--silence-ms 1000] [--forecast-ms 300] [--final-only | --clause-chars "
               "N]\n";
#ifdef VOX_MLX
        std::cout << "         [--model INT8_DIRECTORY [--m4] [--language zh|en|ja|yue] "
                     "[--wired-mib N]]\n";
        std::cout << "         [--translation-model INT4_DIRECTORY --target en]\n";
#endif
#ifdef VOX_MOSS
        std::cout << "         [--tts-model RESIDENT_DIRECTORY]\n";
#endif
        return argc == 1 ? 2 : 0;
    }
    Options options(argc, argv);
    Models models;
    for (std::size_t i = 0; i < options.count(); ++i) Conversation(options, i).run(models);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
