#pragma once

#include "audio.hpp"
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <stdexcept>
#include <vector>

namespace voxstreamkit {

struct Recognition {
    enum class Type { ready, partial, final, done };
    Type type = Type::partial;
    unsigned segment = 0;
    std::uint64_t end_ms = 0;
    std::string text, stable;
    bool idle = false;
    bool limit_hit = false;
    // Commits the old audio window, which may end in the middle of a word.
    bool handoff = false;
    std::optional<double> compute_ms, round_ms, schedule_ms;
};

struct Context {
    std::string source, translation;
};

// send() and receive() run on different threads. cancel() must wake receive().
// Backend implementations own their model-specific caches and tokenization.
struct Recognizer {
    virtual ~Recognizer() = default;
    virtual void open(unsigned silence_ms) = 0;
    virtual void send(std::span<const std::int16_t> pcm) = 0;
    virtual void finish() = 0;
    virtual Recognition receive() = 0;
    virtual void cancel() noexcept = 0;
};

enum class TranslationStatus { normal, repaired, retried, needs_review };

struct Translator {
    virtual ~Translator() = default;
    virtual void cancel() noexcept {}
    // Read on the same worker immediately after a successful translate().
    virtual TranslationStatus last_status() const noexcept { return TranslationStatus::normal; }
    virtual std::string translate(const std::string& text, const std::string& target,
                                  const std::optional<Context>& context) = 0;
    virtual std::string translate_spoken(const std::string& text, const std::string& target,
                                         const std::optional<Context>& context, unsigned) {
        return translate(text, target, context);
    }
};

using AudioSink = std::function<void(std::span<const float>)>;
struct Synthesizer {
    virtual ~Synthesizer() = default;
    virtual void prepare(const std::string&) {}
    virtual void cancel() noexcept {}
    // Synchronous, with incremental mono 48 kHz delivery to the consumer.
    virtual void synthesize(const std::string& text, const std::string& language,
                            const AudioSink& sink) = 0;
    virtual std::vector<std::string> voices() const { return {}; }
    virtual void synthesize_voice(const std::string& text, const std::string& language,
                                  const std::string& voice, const AudioSink& sink) {
        if (!voice.empty()) throw std::invalid_argument("Unsupported voice");
        synthesize(text, language, sink);
    }
};

struct Event {
    enum class Type { recognition, translation, first_audio };
    Type type;
    Recognition recognition;
    std::string translation;
    double since_final_ms = 0;
    bool pretranslated = false;
    TranslationStatus status = TranslationStatus::normal;
};

struct SessionOptions {
    unsigned silence_ms = 1000;
    std::string target;
    unsigned forecast_after_ms = 300;
    std::size_t max_pending = 32;
    bool incremental = true;
    // Opt-in. After this many characters allow a stable Chinese clause to
    // start a new translation, even if the sentence is not yet complete.
    unsigned clause_chars = 0;
};

// A single conversation. Calling finish() consumes all final replies and
// synthesis before returning. Callbacks run on workers, never device threads.
// The caller owns backends and keeps them alive until Session is destroyed.
class Session {
public:
    using Observer = std::function<void(const Event&)>;
    Session(Recognizer& asr, Translator* mt, Synthesizer* speech, SessionOptions options,
            Observer events, AudioSink audio = {});
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    void send(const Packet& packet);
    void finish();
    void cancel() noexcept;
    void check() const;

private:
    class State;
    std::unique_ptr<State> state_;
};

} // namespace voxstreamkit
