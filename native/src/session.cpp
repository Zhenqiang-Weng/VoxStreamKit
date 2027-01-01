#include "voxstreamkit/session.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace voxstreamkit {
namespace {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;

double elapsed(Time since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

struct Stamp {
    std::uint64_t sample;
    unsigned quiet;
    Time time;
};
struct Work {
    Recognition rec;
    Time confirmed;
    std::string translation;
    bool hit = false;
    TranslationStatus status = TranslationStatus::normal;
};

bool matches(const Recognition& a, const Recognition& b) {
    return a.segment == b.segment && a.text == b.text;
}

// The local translation API limits each source to 120 Unicode codepoints.
// Prefer sentence boundaries. Never cut a UTF-8 sequence or omit a suffix.
std::size_t prefix(std::string_view text, unsigned limit) {
    std::size_t end = 0, boundary = 0;
    for (unsigned count = 0; count < limit && end < text.size(); ++count) {
        auto start = end++;
        while (end < text.size() && (text[end] & 0xc0) == 0x80) ++end;
        auto ch = text.substr(start, end - start);
        if (ch == "。" || ch == "？" || ch == "！" || ch == "，" || ch == " " || ch == "!" ||
            ch == "?" || ch == "\n")
            boundary = end;
    }
    return end == text.size() || !boundary ? end : boundary;
}

bool context_safe(std::string_view text, unsigned limit) {
    return prefix(text, limit) == text.size() &&
           text.find_first_of("\r\n") == std::string_view::npos;
}

bool terminated(std::string_view text) {
    return text.ends_with("。") || text.ends_with("？") || text.ends_with("！") ||
           text.ends_with(".") || text.ends_with("?") || text.ends_with("!");
}

bool dependent(std::string_view text) {
    // Keep conditionals, paired negations, and quotes in a single request.
    for (auto word :
         {"如果", "虽然", "只要", "要是", "假如", "即便", "即使", "尽管", "无论", "除非",
          "因为", "不但", "不仅", "不是", "并非", "是否", "“",    "「",   "《",   "（"})
        if (text.find(word) != std::string_view::npos) return true;
    return false;
}

std::size_t sentence(std::string_view text, unsigned clause_chars) {
    unsigned chars = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if ((text[i] & 0xc0) == 0x80) continue;
        auto rest = text.substr(i);
        if (rest.starts_with("。") || rest.starts_with("！") || rest.starts_with("？"))
            return i + 3;
        if (text[i] == '!' || text[i] == '?' ||
            (text[i] == '.' && i + 1 < text.size() && text[i + 1] == ' '))
            return i + 1;
        if (clause_chars && chars >= clause_chars &&
            (rest.starts_with("，") || rest.starts_with("；")) && !dependent(text.substr(0, i)))
            return i + 3;
        ++chars;
    }
    return 0;
}
} // namespace

class Session::State {
public:
    Recognizer& asr;
    Translator* mt;
    Synthesizer* speech;
    SessionOptions config;
    Observer observer;
    AudioSink audio;

    std::mutex mutex, reporting;
    std::condition_variable wake;
    std::exception_ptr failure;
    std::thread decoder, translator, speaker;
    bool stopping = false, decoded = false, translated = false, finished = false;
    std::deque<Stamp> stamps;
    std::deque<Work> confirmed, sentences;
    std::optional<Recognition> forecast;
    std::uint64_t sent = 0;
    unsigned quiet = 0;

    State(Recognizer& a, Translator* m, Synthesizer* s, SessionOptions opts, Observer e,
          AudioSink sink)
        : asr(a), mt(m), speech(s), config(std::move(opts)), observer(std::move(e)),
          audio(std::move(sink)) {
        if (!config.max_pending || (speech && (!audio || !mt)) || (mt && config.target.empty()) ||
            config.clause_chars > 120 || (config.clause_chars && !config.incremental))
            throw std::invalid_argument("Invalid native session configuration");
        try {
            if (speech) speech->prepare(config.target);
            asr.open(config.silence_ms);
            if (asr.receive().type != Recognition::Type::ready)
                throw std::runtime_error("Expected ASR ready");
            if (speech) speaker = start(&State::speak);
            if (mt) translator = start(&State::translate);
            decoder = start(&State::decode);
        } catch (...) {
            stop();
            join();
            throw;
        }
    }

    std::thread start(void (State::*method)()) {
        return std::thread([this, method] {
            try {
                (this->*method)();
            } catch (...) {
                {
                    std::lock_guard lock(mutex);
                    if (!stopping && !failure) failure = std::current_exception();
                }
                stop();
            }
        });
    }

    void stop() noexcept {
        {
            std::lock_guard lock(mutex);
            if (stopping) return;
            stopping = true;
        }
        wake.notify_all();
        asr.cancel();
        if (mt) mt->cancel();
        if (speech) speech->cancel();
    }

    void join() {
        if (decoder.joinable()) decoder.join();
        if (translator.joinable()) translator.join();
        if (speaker.joinable()) speaker.join();
    }

    void report(const Event& event) {
        std::lock_guard lock(reporting);
        if (observer) observer(event);
    }

    void check() {
        std::lock_guard lock(mutex);
        if (failure) std::rethrow_exception(failure);
        if (stopping) throw std::runtime_error("Cancelled");
    }

    void send(const Packet& packet) {
        check();
        if (finished || !packet.count || packet.count > speech_frames ||
            packet.end_sample != sent + packet.count)
            throw std::logic_error("Non-contiguous packet or closed input");
        quiet = packet.voiced ? 0 : std::min(10000u, quiet + packet.count * 1000 / speech_rate);
        sent = packet.end_sample;
        {
            std::lock_guard lock(mutex);
            if (stamps.size() == 500) throw std::runtime_error("ASR stopped acknowledging input");
            stamps.push_back({sent, quiet, Clock::now()});
        }
        try {
            asr.send(std::span(packet.pcm).first(packet.count));
        } catch (...) {
            check();
            throw;
        }
    }

    // Called with mutex held. A source may exceed the HTTP backend limit
    // even when the in-process recognizer emits a single final.
    void enqueue(const Recognition& rec, std::string_view ready, Time now) {
        while (!ready.empty()) {
            auto part = ready.substr(0, prefix(ready, 120));
            ready.remove_prefix(part.size());
            if (part.find_first_not_of(" \r\n\t") == std::string_view::npos) continue;
            if (confirmed.size() >= config.max_pending)
                throw std::runtime_error("Translation backlog full");
            auto piece = rec;
            piece.text = part;
            piece.stable = piece.text;
            piece.type = Recognition::Type::final;
            piece.handoff = false;
            confirmed.push_back({std::move(piece), now, {}});
        }
    }

    void decode() {
        std::optional<Recognition> last;
        Recognition carry;
        std::string submitted;
        for (;;) {
            auto rec = asr.receive();
            const auto now = Clock::now();
            if (rec.type == Recognition::Type::done) {
                {
                    std::lock_guard lock(mutex);
                    if (submitted.size() < carry.text.size())
                        enqueue(carry, std::string_view(carry.text).substr(submitted.size()), now);
                    decoded = true;
                    forecast.reset();
                }
                wake.notify_all();
                return;
            }
            if (rec.type == Recognition::Type::ready)
                throw std::runtime_error("Unexpected second ready");
            unsigned pause = 0;
            {
                std::lock_guard lock(mutex);
                if (stopping) return;
                // The final PCM packet may end at a fractional millisecond.
                while (!stamps.empty() &&
                       stamps.front().sample * 1000 / speech_rate <= rec.end_ms) {
                    auto& stamp = stamps.front();
                    if (stamp.sample * 1000 / speech_rate == rec.end_ms) {
                        pause = stamp.quiet;
                        rec.round_ms = elapsed(stamp.time);
                    }
                    stamps.pop_front();
                }
            }
            if (rec.idle) continue;
            report({Event::Type::recognition, rec, {}});
            if (!mt) continue;
            {
                std::lock_guard lock(mutex);
                bool final = rec.type == Recognition::Type::final;
                // Preserve the original ASR event for clients. Only MT joins
                // the tail of a handoff to the next window's stable prefix.
                if (!carry.text.empty()) {
                    rec.text.insert(0, carry.text);
                    rec.stable.insert(0, carry.text);
                }
                auto available = std::string_view(final ? rec.text : rec.stable);
                if (!available.starts_with(submitted) || !rec.text.starts_with(submitted))
                    throw std::runtime_error("Recognizer revised confirmed text");
                auto rest = available.substr(submitted.size());
                while (!rest.empty()) {
                    auto end = final && !rec.handoff ? rest.size()
                               : (config.incremental || rec.handoff)
                                   ? sentence(rest, config.clause_chars)
                                   : 0;
                    if (!end && rec.handoff) {
                        // Cap a punctuation-free carry to one request.
                        end = prefix(rest, 120);
                        if (end == rest.size()) break;
                    }
                    if (!end) break;
                    auto ready = rest.substr(0, end);
                    rest.remove_prefix(end);
                    submitted.append(ready);
                    enqueue(rec, ready, now);
                }
                if (final) {
                    if (rec.handoff && !rest.empty()) {
                        carry = rec;
                        carry.text = rest;
                        carry.stable = carry.text;
                    } else
                        carry = {};
                    submitted.clear();
                    forecast.reset();
                    last.reset();
                } else {
                    rec.text.erase(0, submitted.size());
                    rec.stable.erase(0, submitted.size());
                    // Only speculate after a real pause and repeated punctuation.
                    // A forecast never enters the speaker queue on its own.
                    if (forecast && !matches(*forecast, rec)) forecast.reset();
                    if (config.forecast_after_ms && pause >= config.forecast_after_ms && last &&
                        matches(*last, rec) && terminated(rec.text) &&
                        prefix(rec.text, 120) == rec.text.size() && confirmed.empty())
                        forecast = rec;
                    last = rec;
                }
            }
            wake.notify_all();
        }
    }

    void translate() {
        std::optional<Work> cached;
        std::optional<Context> context;
        for (;;) {
            Work work;
            bool preview = false;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock,
                          [&] { return stopping || decoded || !confirmed.empty() || forecast; });
                if (stopping) return;
                if (!confirmed.empty()) {
                    work = std::move(confirmed.front());
                    confirmed.pop_front();
                } else if (decoded) {
                    translated = true;
                    wake.notify_all();
                    return;
                } else {
                    work.rec = std::move(*forecast);
                    forecast.reset();
                    preview = true;
                }
            }
            if (cached && matches(cached->rec, work.rec)) {
                if (preview) continue;
                work.translation = std::move(cached->translation);
                work.hit = cached->confirmed <= work.confirmed;
                work.status = cached->status;
            } else {
                try {
                    work.translation = mt->translate(work.rec.text, config.target, context);
                    work.status = mt->last_status();
                    if (work.translation.empty()) throw std::runtime_error("Empty translation");
                } catch (...) {
                    if (preview) continue;
                    throw;
                }
            }
            if (preview) {
                work.confirmed = Clock::now(); // completion time of the speculative reply
                cached = std::move(work);
                continue;
            }
            cached.reset();
            if (work.status != TranslationStatus::needs_review &&
                context_safe(work.rec.text, 120) && context_safe(work.translation, 384))
                context = Context{work.rec.text, work.translation};
            else
                context.reset();
            check();
            report({Event::Type::translation, work.rec, work.translation, elapsed(work.confirmed),
                    work.hit, work.status});
            if (speech) {
                std::lock_guard lock(mutex);
                if (sentences.size() >= config.max_pending)
                    throw std::runtime_error("Speech backlog full");
                sentences.push_back(std::move(work));
                wake.notify_all();
            }
        }
    }

    void speak() {
        for (;;) {
            Work work;
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return stopping || translated || !sentences.empty(); });
                if (stopping) return;
                if (sentences.empty()) return;
                work = std::move(sentences.front());
                sentences.pop_front();
            }
            bool first = true;
            speech->synthesize(work.translation, config.target, [&](auto block) {
                check();
                if (block.empty()) return;
                if (first) {
                    report({Event::Type::first_audio, work.rec, work.translation,
                            elapsed(work.confirmed), work.hit, work.status});
                    first = false;
                }
                audio(block);
            });
            if (first) throw std::runtime_error("Empty synthesis");
            audio({}); // EOF flushes short phrases without waiting for preroll
        }
    }
};

Session::Session(Recognizer& asr, Translator* mt, Synthesizer* speech, SessionOptions options,
                 Observer observer, AudioSink sink)
    : state_(std::make_unique<State>(asr, mt, speech, std::move(options), std::move(observer),
                                     std::move(sink))) {}

Session::~Session() {
    if (!state_->finished) state_->stop();
    state_->join();
}
void Session::send(const Packet& packet) {
    state_->send(packet);
}
void Session::check() const {
    state_->check();
}
void Session::cancel() noexcept {
    state_->stop();
}

void Session::finish() {
    if (state_->finished) return;
    state_->check();
    state_->asr.finish();
    state_->join();
    state_->check();
    state_->finished = true;
}
} // namespace voxstreamkit
