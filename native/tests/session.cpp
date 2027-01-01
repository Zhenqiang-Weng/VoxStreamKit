#include "voxstreamkit/session.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <vector>

using namespace voxstreamkit;
using namespace std::chrono_literals;

namespace {
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

class MockASR final : public Recognizer {
    std::mutex lock_;
    std::condition_variable cv_;
    std::deque<Recognition> queue_;
    bool closed_ = false;

public:
    unsigned total = 0;
    void emit(Recognition::Type type, unsigned segment = 0, std::string text = {},
              std::string stable = {}, bool handoff = false) {
        std::lock_guard lock(lock_);
        Recognition r;
        r.type = type;
        r.text = text;
        r.stable = stable;
        r.end_ms = total / 16;
        r.segment = segment;
        r.handoff = handoff;
        queue_.push_back(std::move(r));
        cv_.notify_one();
    }
    void open(unsigned) override { emit(Recognition::Type::ready); }
    void send(std::span<const std::int16_t> pcm) override { total += pcm.size(); }
    void finish() override { emit(Recognition::Type::done); }
    Recognition receive() override {
        std::unique_lock lock(lock_);
        if (!cv_.wait_for(lock, 3s, [&] { return closed_ || !queue_.empty(); }))
            throw std::runtime_error("Decoder timeout");
        if (closed_) throw std::runtime_error("Cancelled");
        auto reply = std::move(queue_.front());
        queue_.pop_front();
        return reply;
    }
    void cancel() noexcept override {
        std::lock_guard lock(lock_);
        closed_ = true;
        cv_.notify_all();
    }
};

struct Translation final : Translator {
    std::vector<std::string> sources;
    std::vector<std::optional<Context>> contexts;
    std::mutex lock;
    std::condition_variable cv;
    bool error = false;
    TranslationStatus last_status() const noexcept override {
        return !sources.empty() && sources.back() == "待核对。" ? TranslationStatus::needs_review
                                                                : TranslationStatus::normal;
    }

    std::string translate(const std::string& text, const std::string& target,
                          const std::optional<Context>& context) override {
        if (error) throw std::runtime_error("MT unavailable");
        require(target == "en", "language");
        std::lock_guard guard(lock);
        sources.push_back(text);
        contexts.push_back(context);
        cv.notify_all();
        return "en " + text;
    }
    void wait_for_preview() {
        std::unique_lock guard(lock);
        require(cv.wait_for(guard, 2s, [&] { return !sources.empty(); }), "missing forecast");
    }
};

struct Speech final : Synthesizer {
    std::vector<std::string> spoken;
    void synthesize(const std::string& sentence, const std::string&,
                    const AudioSink& sink) override {
        spoken.push_back(sentence);
        std::array<float, 10> frames{};
        sink(frames);
        sink(frames);
    }
};

void conversation(bool rewrite) {
    MockASR asr;
    Translation mt;
    Speech tts;
    SessionOptions options;
    options.target = "en";
    unsigned flush = 0, frames = 0, finals = 0, initial = 0;
    Session session(
        asr, &mt, &tts, options,
        [&](const Event& e) {
            if (e.type == Event::Type::first_audio) ++initial;
            if (e.type == Event::Type::recognition &&
                e.recognition.type == Recognition::Type::final)
                ++finals;
        },
        [&](std::span<const float> block) {
            frames += block.size();
            flush += block.empty();
        });
    for (unsigned i = 1; i <= 20; ++i) {
        Packet packet;
        packet.end_sample = speech_frames * i;
        packet.count = speech_frames;
        session.send(packet);
        if (i % 10 == 0) asr.emit(Recognition::Type::partial, 0, "今天上午。");
    }
    mt.wait_for_preview();
    std::string correct = rewrite ? "明天上午。" : "今天上午。";
    asr.emit(Recognition::Type::final, 0, correct);
    asr.emit(Recognition::Type::final, 1, "九点开会。");
    asr.emit(Recognition::Type::final, 2, {});
    session.finish();
    session.finish();
    require(asr.total == 20 * speech_frames && finals == 3, "missing final");
    require(mt.sources.size() == (rewrite ? 3 : 2), "cache promotion");
    require(mt.contexts.back() && mt.contexts.back()->source == correct, "invalid context");
    require(tts.spoken == std::vector<std::string>{"en " + correct, "en 九点开会。"},
            "unconfirmed preview spoke or wrong order");
    require(flush == 2 && initial == 2 && frames == 40, "lost audio tail");
}

void long_source() {
    MockASR asr;
    Translation mt;
    SessionOptions options;
    options.target = "en";
    Session session(asr, &mt, nullptr, options, {});
    std::string text;
    for (int i = 0; i < 275; ++i) text += i == 108 ? "，" : "语";
    asr.emit(Recognition::Type::final, 0, text);
    session.finish();
    require(mt.sources.size() == 3 && mt.sources[0].size() == 109 * 3 &&
                mt.sources[0] + mt.sources[1] + mt.sources[2] == text,
            "long UTF-8 split");
    require(mt.contexts[1] && mt.contexts[1]->source == mt.sources.front(), "UTF-8 context");
}

void incremental(bool enabled) {
    MockASR asr;
    Translation mt;
    Speech voice;
    SessionOptions options;
    options.target = "en";
    options.incremental = enabled;
    Session session(asr, &mt, &voice, options, {}, [](auto) {});
    asr.emit(Recognition::Type::partial, 0, "明天。下午", "明天。");
    if (enabled) mt.wait_for_preview();
    asr.emit(Recognition::Type::partial, 0, "明天。上午。九点", "明天。上午。");
    asr.emit(Recognition::Type::partial, 0, "明天。上午。九点。", "明天。上午。");
    asr.emit(Recognition::Type::final, 0, "明天。上午。九点。");
    asr.emit(Recognition::Type::final, 1, "明天。");
    session.finish();
    std::vector<std::string> expected =
        enabled ? std::vector<std::string>{"en 明天。", "en 上午。", "en 九点。", "en 明天。"}
                : std::vector<std::string>{"en 明天。上午。九点。", "en 明天。"};
    require(voice.spoken == expected, "duplicate or missing incremental sentence");
}

void handoff(bool incremental) {
    MockASR asr;
    Translation mt;
    SessionOptions opts;
    opts.target = "en";
    opts.incremental = incremental;
    std::string transcript;
    Session session(asr, &mt, nullptr, opts, [&](const Event& event) {
        if (event.type == Event::Type::recognition &&
            event.recognition.type == Recognition::Type::final)
            transcript += event.recognition.text;
    });
    asr.emit(Recognition::Type::partial, 0, "你好。我也", "你好。");
    asr.emit(Recognition::Type::final, 0, "你好。我也不能", {}, true);
    asr.emit(Recognition::Type::partial, 1, "说这很对。", "说这");
    asr.emit(Recognition::Type::final, 1, "说这", {}, true);
    asr.emit(Recognition::Type::partial, 2, "是错的。", "是错的。");
    asr.emit(Recognition::Type::final, 2, "是错的。");
    asr.emit(Recognition::Type::final, 3, "尾句", {}, true);
    session.finish();
    require(mt.sources == std::vector<std::string>{"你好。", "我也不能说这是错的。", "尾句"},
            "audio window split a translation");
    std::string joined;
    for (auto& s : mt.sources) joined += s;
    require(joined == transcript, "handoff changed ASR or lost a source span");
}

void clauses() {
    MockASR asr;
    Translation mt;
    SessionOptions opts;
    opts.target = "en";
    opts.clause_chars = 6;
    Session session(asr, &mt, nullptr, opts, {});
    for (std::string text : {"大家先往前走，第二排跟上。", "如果明天上午下雨，活动取消。",
                             "价格不是十五元，是五十元。", "温度为3.5度。"}) {
        asr.emit(Recognition::Type::partial, 0, text, text);
        asr.emit(Recognition::Type::final, 0, text);
    }
    session.finish();
    require(mt.sources == std::vector<std::string>{"大家先往前走，", "第二排跟上。",
                                                   "如果明天上午下雨，活动取消。",
                                                   "价格不是十五元，是五十元。", "温度为3.5度。"},
            "split a dependent clause or decimal");
}

void warning() {
    MockASR asr;
    Translation mt;
    Speech voice;
    SessionOptions opts;
    opts.target = "en";
    unsigned warnings = 0;
    Session session(
        asr, &mt, &voice, opts,
        [&](const Event& event) { warnings += event.status == TranslationStatus::needs_review; },
        [](auto) {});
    for (unsigned i = 1; i <= 20; ++i) {
        Packet packet;
        packet.end_sample = speech_frames * i;
        packet.count = speech_frames;
        session.send(packet);
        if (i % 10 == 0) asr.emit(Recognition::Type::partial, 0, "待核对。");
    }
    mt.wait_for_preview();
    asr.emit(Recognition::Type::final, 0, "待核对。");
    asr.emit(Recognition::Type::final, 1, "新句子。");
    session.finish();
    require(warnings == 2 && mt.contexts.size() == 2 && !mt.contexts.back(),
            "lost forecast warning or reused unreliable context");
}

void revised_prefix() {
    MockASR asr;
    Translation mt;
    SessionOptions opts;
    opts.target = "en";
    Session session(asr, &mt, nullptr, opts, {});
    asr.emit(Recognition::Type::partial, 0, "明天。上午", "明天。");
    mt.wait_for_preview();
    asr.emit(Recognition::Type::final, 0, "今天。上午。");
    try {
        session.finish();
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "Recognizer revised confirmed text",
                "reported a different worker error");
        return;
    }
    throw std::runtime_error("unexpected replacement of committed speech");
}

void fractional_end() {
    MockASR asr;
    bool measured = false;
    Session session(asr, nullptr, nullptr, {},
                    [&](const Event& event) { measured = event.recognition.round_ms.has_value(); });
    Packet packet;
    packet.end_sample = packet.count = 319;
    session.send(packet);
    asr.emit(Recognition::Type::final, 0, "结尾。");
    session.finish();
    require(measured, "missing round timing on a short final packet");
}

void overflow() {
    MockASR asr;
    Translation mt;
    SessionOptions opts;
    opts.max_pending = 1;
    opts.target = "en";
    Session session(asr, &mt, nullptr, opts, {});
    asr.emit(Recognition::Type::final, 0, std::string(200, 's'));
    try {
        session.finish();
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "Translation backlog full", "bad queue error");
        return;
    }
    throw std::runtime_error("missing backlog cap");
}

void failure() {
    MockASR asr;
    Translation mt;
    mt.error = true;
    SessionOptions opts;
    opts.target = "en";
    Session session(asr, &mt, nullptr, opts, {});
    asr.emit(Recognition::Type::final, 0, "测试");
    try {
        session.finish();
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == "MT unavailable", "masked worker error");
        return;
    }
    throw std::runtime_error("missing worker error");
}

void cancel() {
    MockASR asr;
    Session session(asr, nullptr, nullptr, {}, {});
    Packet packet;
    packet.count = 1;
    bool rejected = false;
    try {
        session.send(packet);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    require(rejected, "broken audio clock");
    session.cancel();
    session.cancel();
    try {
        session.check();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("cancel failed");
}
} // namespace

int main() try {
    conversation(false);
    conversation(true);
    long_source();
    incremental(false);
    incremental(true);
    handoff(false);
    handoff(true);
    clauses();
    warning();
    revised_prefix();
    fractional_end();
    overflow();
    failure();
    cancel();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
