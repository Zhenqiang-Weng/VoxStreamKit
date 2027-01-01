#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// Portable, bounded, single-owner inference scheduler. Neither connection
// threads nor the client of this API need access to model or GPU objects.
namespace voxstreamkit::batching {
using Clock = std::chrono::steady_clock;
inline constexpr std::size_t samples = 3200;
inline constexpr unsigned long_prefill_rows = 48;

struct Config {
    unsigned max_sessions = 8, max_batch = 4;
    double wait_ms = 1;
    bool protect_decode = true;
    bool trace = false;
};

struct Options {
    int silence_ms = 0, silence_db = -48;
    unsigned fusion_rounds = 0;
    void validate() const;
};

struct Handoff {
    std::size_t dropped = 0;
    int prepared = 0;
    double compute_ms = 0;
};

struct Event {
    std::uint64_t segment = 0;
    double end_ms = 0;
    std::string text, stable;
    bool final = false, limited = false, endpoint = false, idle = false;
    std::optional<double> compute_ms, turn_ms;
    std::optional<Handoff> handoff;
    unsigned replayed_audio = 0, retry_tokens = 0, retry_accepted = 0;
};

struct Timing {
    Clock::time_point received, submitted, started, finished;
    double prefill_ms = 0, decode_ms = 0, requeue_ms = 0, worker_cpu_ms = 0;
    double background_ms = 0, blocked_ms = 0, mixed_ms = 0, long_mixed_ms = 0;
    unsigned continuations = 0, mixed = 0, long_mixed = 0;
    unsigned prefill_rows = 0, estimated_rows = 0, largest_mixed_rows = 0;
};

struct Reply {
    std::vector<Event> events;
    bool done = false;
    std::string error;
    std::optional<Timing> timing{};
};

struct Input {
    std::vector<std::int16_t> pcm;
    bool finish = false;
    Clock::time_point received{};
};

// One fresh chunk OR one continuation per slot. Return a Reply only on
// completion of that chunk. All pointers are valid for a single step.
struct Work {
    unsigned slot;
    const Input* input;
    std::optional<Reply> reply;
    bool prepare = false;
    // Hints for bounding interference from long audio/text prefill.
    bool heavy = false, next_heavy = false, rollover_due = false;
    // Projected rows for the next complete input. Zero means unknown.
    unsigned next_rows = 0;
};
struct StepStats {
    unsigned encoder = 0, forward = 0;
    bool mixed = false;
    unsigned replayed = 0;
    bool long_mixed = false;
    unsigned prefill_rows = 0;
};

struct Processor {
    virtual ~Processor() = default;
    virtual void reset(unsigned slot, const Options&) = 0;
    virtual void release(unsigned slot) = 0;
    virtual StepStats step(std::span<Work> jobs) = 0;
    virtual unsigned prepare(unsigned) { return 0; }
};

struct Metrics {
    unsigned active = 0;
    std::uint64_t opened = 0, reused = 0, mixed = 0, protected_steps = 0, prepared = 0,
                  replayed = 0, preparation_failures = 0, failures = 0;
    std::uint64_t priority_steps = 0, deferred = 0, deadline_preparations = 0;
    std::uint64_t long_mixed = 0;
    std::vector<std::uint64_t> forward, encoder;
    bool stopped = false;
};

struct Shared;
struct Ticket;
class Stream {
    friend class Scheduler;
    std::shared_ptr<Shared> shared_;
    std::shared_ptr<Ticket> ticket_;
    Stream(std::shared_ptr<Shared>, std::shared_ptr<Ticket>);

public:
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    // One producer, one consumer. Both unblock on cancel. finish accepts a
    // final short chunk, including empty input after an exact chunk boundary.
    bool submit(Input input);
    std::optional<Reply> receive();
    void cancel();
};

class Scheduler {
    struct Thread;
    std::shared_ptr<Shared> shared_;
    std::unique_ptr<Thread> thread_;

public:
    using Factory = std::function<std::unique_ptr<Processor>()>;
    Scheduler(Config config, Factory factory);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;
    std::unique_ptr<Stream> open(Options options = {});
    Metrics metrics() const;
};
} // namespace voxstreamkit::batching
