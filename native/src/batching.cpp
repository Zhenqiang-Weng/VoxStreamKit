#include "voxstreamkit/batching.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <future>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <ctime>

namespace voxstreamkit::batching {
using namespace std::chrono_literals;
namespace {
constexpr std::size_t depth = 8;
double cpu_ms() {
#ifdef CLOCK_THREAD_CPUTIME_ID
    timespec ts{};
    if (!clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
#endif
    return 0;
}
double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}
struct Packet {
    Input input;
    Clock::time_point queued;
};
} // namespace

void Options::validate() const {
    if (silence_ms && (silence_ms < 400 || silence_ms > 10000))
        throw std::invalid_argument("silence_ms must be 0 or 400..10000");
    if (silence_db < -80 || silence_db > -20)
        throw std::invalid_argument("silence_db must be -80..-20");
    if (fusion_rounds && (fusion_rounds < 3 || fusion_rounds > 5))
        throw std::invalid_argument("fusion_rounds must be 0, 3, 4 or 5");
}

struct Ticket {
    unsigned slot;
    Options options;
    std::deque<Packet> incoming;
    std::deque<Reply> outgoing;
    bool finishing = false, done = false, cancelled = false;
    // Only the scheduler thread touches the following members.
    bool running = false, prepare = false, heavy = false, next_heavy = false;
    unsigned next_rows = 0;
    Clock::time_point started, due, prepare_by;
    Timing timing;
    double background_ms = 0;
    std::uint64_t order = 0;
};
using Handle = std::shared_ptr<Ticket>;

struct Shared {
    Config config;
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<Handle> slots;
    std::vector<bool> used;
    Metrics stats;

    explicit Shared(Config c) : config(c), slots(c.max_sessions), used(c.max_sessions) {
        stats.forward.resize(c.max_batch + 1);
        stats.encoder.resize(c.max_batch + 1);
    }
    void stop() {
        std::lock_guard lock(mutex);
        stats.stopped = true;
        changed.notify_all();
    }
};

Stream::Stream(std::shared_ptr<Shared> s, Handle h)
    : shared_(std::move(s)), ticket_(std::move(h)) {}
Stream::~Stream() {
    cancel();
}
void Stream::cancel() {
    auto& s = *shared_;
    std::lock_guard lock(s.mutex);
    if (!ticket_->cancelled) {
        ticket_->cancelled = true;
        s.slots[ticket_->slot].reset();
        --s.stats.active;
        s.changed.notify_all();
    }
}
bool Stream::submit(Input input) {
    if (input.finish ? input.pcm.size() >= samples : input.pcm.size() != samples)
        throw std::invalid_argument("Expected one 200 ms chunk or a short tail at finish");
    auto& s = *shared_;
    auto& t = *ticket_;
    std::unique_lock lock(s.mutex);
    s.changed.wait(lock, [&] {
        return t.incoming.size() < depth || t.cancelled || t.done || t.finishing || s.stats.stopped;
    });
    if (t.cancelled || t.done || t.finishing || s.stats.stopped) return false;
    t.finishing = input.finish;
    t.incoming.push_back({std::move(input), Clock::now()});
    s.changed.notify_all();
    return true;
}
std::optional<Reply> Stream::receive() {
    auto& s = *shared_;
    auto& t = *ticket_;
    std::unique_lock lock(s.mutex);
    s.changed.wait(lock,
                   [&] { return !t.outgoing.empty() || t.cancelled || t.done || s.stats.stopped; });
    if (t.cancelled || t.outgoing.empty()) return {};
    auto reply = std::move(t.outgoing.front());
    t.outgoing.pop_front();
    s.changed.notify_all();
    return reply;
}

namespace {
// The owner never holds the transport lock while calling into a model. A
// disconnected slot may already have a new occupant when a GPU step returns.
// Keep the old ticket alive until then and check its identity before publishing.
class Worker {
    Shared& s;
    Processor& backend;
    std::vector<Handle> owner, ready;
    std::vector<Work> jobs;
    std::vector<Input> inputs;
    std::uint64_t clock = 0;
    unsigned guard = 0;
    double ms_per_row = 0.6;
    std::chrono::duration<double, std::milli> budget{30};
    Clock::time_point prepare_begin, prepare_end;

    // New audio can join an ongoing decode on its next step. A large
    // confirmation can take several times as long as a continuation, so
    // protect an older decode while the new arrival has ample time left.
    bool protect(Clock::time_point now, Clock::time_point oldest) {
        if (!s.config.protect_decode || s.config.max_batch <= 1 || oldest > now) return false;
        auto active = Clock::time_point::max();
        bool finishing = false, unknown = false, heavy = false;
        unsigned incoming = 0;
        std::uint64_t rows = 0;
        for (auto& t : ready) {
            if (t->running) {
                active = std::min(active, t->started);
                finishing |= t->heavy;
            } else {
                ++incoming;
                rows += t->next_rows;
                unknown |= !t->next_rows || t->incoming.front().input.finish;
                heavy |= (!t->next_rows && t->next_heavy) || t->incoming.front().input.finish;
            }
        }
        if (active > oldest) return false;
        heavy |= rows >= long_prefill_rows || (unknown && incoming > 1);
        // A single large prompt can be more expensive than two previews.
        // Bound the preference by both work and the oldest waiting input.
        bool urgent = now - active >= 70ms && oldest - active >= 20ms;
        double limit = urgent ? 80 : heavy ? 60 : 40;
        if (heavy && !unknown) {
            // Leave a 50 ms allowance for the last protected step, the
            // incoming request's own decode and the trip back to the client.
            limit = std::min(80., 200. - 50. - ms_per_row * rows);
        }
        auto steps = urgent ? 7u : heavy ? 6u : 3u;
        if (ms(now - oldest) >= limit || guard >= steps || !(heavy || finishing || urgent))
            return false;
        s.stats.protected_steps += heavy;
        ++s.stats.priority_steps;
        return true;
    }

    bool select(std::unique_lock<std::mutex>& lock) {
        while (!s.stats.stopped) {
            // Release outside the mutex, then take a fresh snapshot. A
            // submit or stop during release must not lose its wakeup.
            bool changed = false;
            for (unsigned i = 0; i < owner.size(); ++i) {
                if (owner[i] && owner[i] != s.slots[i]) {
                    owner[i].reset();
                    lock.unlock();
                    backend.release(i);
                    lock.lock();
                    changed = true;
                }
            }
            if (changed) continue;
            ready.clear();
            Handle idle;
            auto oldest = Clock::time_point::max();
            auto due = Clock::time_point::max();
            auto now = Clock::now();
            bool decoding = false;
            for (unsigned i = 0; i < owner.size(); ++i) {
                auto t = s.slots[i];
                if (!t || t->done) continue;
                if (t->due > now) due = std::min(t->due, due);
                if (!t->running && (t->incoming.empty() || t->outgoing.size() >= depth)) {
                    if (t->prepare && (!idle || t->prepare_by < idle->prepare_by)) idle = t;
                    continue;
                }
                ready.push_back(t);
                if (t->running)
                    decoding = true;
                else
                    oldest = std::min(oldest, t->incoming.front().queued);
            }
            if (ready.empty()) {
                if (idle && !idle->cancelled) {
                    // Avoid starting a background overlap just before an
                    // expected PCM arrival. Give the last window a deadline.
                    if (s.config.protect_decode && due != Clock::time_point::max() &&
                        due - now < budget) {
                        if (now + budget <= idle->prepare_by &&
                            idle->prepare_by <= due + 130ms + budget)
                            ++s.stats.deadline_preparations;
                        else {
                            ++s.stats.deferred;
                            s.changed.wait_until(lock, due + 2ms);
                            continue;
                        }
                    }
                    idle->prepare = false;
                    lock.unlock();
                    unsigned count = 0;
                    bool failed = false;
                    try {
                        count = backend.prepare(idle->slot);
                    } catch (const std::exception& ex) {
                        std::cerr << "Overlap preparation failed: " << ex.what() << '\n';
                        failed = true;
                    }
                    lock.lock();
                    prepare_begin = now;
                    prepare_end = Clock::now();
                    idle->background_ms += ms(prepare_end - prepare_begin);
                    if (count) {
                        using Ms = std::chrono::duration<double, std::milli>;
                        budget =
                            0.75 * budget + 0.25 * std::min(Ms(100), Ms(prepare_end - now) * 1.25);
                    }
                    s.stats.prepared += count;
                    s.stats.preparation_failures += failed;
                } else {
                    s.changed.wait(lock);
                }
                continue;
            }
            if (!decoding && ready.size() < std::min(s.stats.active, s.config.max_batch)) {
                auto due = oldest + std::chrono::duration<double, std::milli>(s.config.wait_ms);
                if (now < due) {
                    s.changed.wait_until(lock, due);
                    continue;
                }
            }
            if (decoding && protect(now, oldest)) {
                std::erase_if(ready, [](auto& t) { return !t->running; });
                ++guard;
            } else
                guard = 0;
            std::stable_sort(ready.begin(), ready.end(),
                             [](auto& a, auto& b) { return a->order < b->order; });
            if (ready.size() > s.config.max_batch) ready.resize(s.config.max_batch);
            return true;
        }
        return false;
    }

public:
    Worker(Shared& shared, Processor& b) : s(shared), backend(b), owner(s.config.max_sessions) {
        ready.reserve(owner.size());
        jobs.reserve(s.config.max_batch);
        inputs.reserve(s.config.max_batch);
    }
    void run() {
        std::unique_lock lock(s.mutex);
        while (select(lock)) {
            jobs.clear();
            inputs.clear();
            for (auto& t : ready) {
                t->order = ++clock;
                Work job{t->slot, nullptr, {}};
                if (!t->running) {
                    t->started = t->incoming.front().queued;
                    t->due = t->started + 200ms;
                    inputs.emplace_back(std::move(t->incoming.front().input));
                    job.input = &inputs.back();
                    t->incoming.pop_front();
                    t->running = true;
                }
                jobs.push_back(std::move(job));
            }
            s.changed.notify_all();
            lock.unlock();
            StepStats stats;
            auto begin = Clock::now();
            double cpu = s.config.trace ? cpu_ms() : 0;
            try {
                for (auto& t : ready) {
                    if (owner[t->slot] != t) {
                        backend.reset(t->slot, t->options);
                        owner[t->slot] = t;
                    }
                }
                stats = backend.step(jobs);
                if (stats.forward > jobs.size() || stats.encoder > jobs.size())
                    throw std::logic_error("Invalid processor batch statistics");
            } catch (const std::exception& ex) {
                // Never resume a partially mutated KV cache.
                std::cerr << "Inference step failed: " << ex.what() << '\n';
                for (auto& j : jobs) j.reply = Reply{{}, false, "Recognition failed"};
                stats = {};
            }
            auto end = Clock::now();
            auto duration = ms(end - begin);
            if (stats.prefill_rows >= long_prefill_rows) {
                // Fit the cost of long batches on this device. A single
                // stall should not suppress protection for later sessions.
                double sample = std::clamp(duration / stats.prefill_rows, 0.1, 2.);
                ms_per_row += (sample - ms_per_row) / 8;
            }
            if (s.config.trace) {
                auto busy = cpu_ms() - cpu;
                unsigned estimate = 0;
                for (std::size_t i = 0; i < jobs.size(); ++i) {
                    if (!jobs[i].input) continue;
                    if (jobs[i].input->finish || !ready[i]->next_rows) {
                        estimate = 0;
                        break;
                    }
                    estimate += ready[i]->next_rows;
                }
                for (std::size_t i = 0; i < jobs.size(); ++i) {
                    auto& job = jobs[i];
                    auto& t = *ready[i];
                    auto& tr = t.timing;
                    if (job.input) {
                        tr = {};
                        tr.received = job.input->received == Clock::time_point{}
                                          ? t.started
                                          : job.input->received;
                        tr.submitted = t.started;
                        tr.started = begin;
                        tr.prefill_ms = duration;
                        tr.prefill_rows = stats.prefill_rows;
                        tr.estimated_rows = estimate;
                        tr.blocked_ms = std::max(0., ms(std::min(prepare_end, begin) -
                                                        std::max(t.started, prepare_begin)));
                    } else {
                        tr.requeue_ms += ms(begin - tr.finished);
                        ++tr.continuations;
                        tr.decode_ms += duration;
                        if (stats.mixed) {
                            ++tr.mixed;
                            tr.mixed_ms += duration;
                            tr.largest_mixed_rows =
                                std::max(tr.largest_mixed_rows, stats.prefill_rows);
                        }
                        if (stats.long_mixed) {
                            ++tr.long_mixed;
                            tr.long_mixed_ms += duration;
                        }
                    }
                    tr.worker_cpu_ms += busy;
                    tr.finished = end;
                    if (job.reply) {
                        for (auto& event : job.reply->events)
                            if (event.handoff) {
                                tr.background_ms = t.background_ms;
                                t.background_ms = 0;
                            }
                        job.reply->timing = tr;
                    }
                }
            }
            lock.lock();
            if (stats.encoder) ++s.stats.encoder[stats.encoder];
            if (stats.forward) ++s.stats.forward[stats.forward];
            s.stats.mixed += stats.mixed;
            s.stats.long_mixed += stats.long_mixed;
            s.stats.replayed += stats.replayed;
            for (std::size_t i = 0; i < ready.size(); ++i) {
                auto& t = ready[i];
                auto& job = jobs[i];
                if (t->cancelled) continue;
                t->heavy = job.heavy;
                if (!job.reply) continue;
                t->running = false;
                t->next_heavy = job.next_heavy;
                t->next_rows = job.next_rows;
                if (job.prepare) {
                    t->prepare = true;
                    t->prepare_by = job.rollover_due ? t->due : Clock::time_point::max();
                }
                auto& r = *job.reply;
                t->done = r.done || !r.error.empty();
                s.stats.failures += !r.error.empty();
                t->outgoing.emplace_back(std::move(r));
            }
            s.changed.notify_all();
        }
    }
};
} // namespace

struct Scheduler::Thread {
    std::thread worker;
    ~Thread() {
        if (worker.joinable()) worker.join();
    }
};

Scheduler::Scheduler(Config config, Factory factory) {
    if (!config.max_sessions || config.max_sessions > 128 || !config.max_batch ||
        config.max_batch > config.max_sessions || !std::isfinite(config.wait_ms) ||
        config.wait_ms < 0 || config.wait_ms > 100)
        throw std::invalid_argument("Invalid session count, batch size or wait time");
    shared_ = std::make_shared<Shared>(config);
    thread_ = std::make_unique<Thread>();
    std::promise<void> ready;
    auto loaded = ready.get_future();
    thread_->worker = std::thread(
        [s = shared_, factory = std::move(factory), promise = std::move(ready)]() mutable {
            try {
                auto processor = factory();
                if (!processor) throw std::logic_error("Empty model");
                Worker worker(*s, *processor);
                promise.set_value();
                worker.run();
            } catch (...) {
                s->stop();
                try {
                    promise.set_exception(std::current_exception());
                } catch (const std::future_error&) {
                    std::cerr << "Inference scheduler stopped\n";
                }
            }
        });
    loaded.get();
}
Scheduler::~Scheduler() {
    shared_->stop();
}
std::unique_ptr<Stream> Scheduler::open(Options options) {
    options.validate();
    auto& s = *shared_;
    std::lock_guard lock(s.mutex);
    if (s.stats.stopped) return {};
    for (unsigned i = 0; i < s.slots.size(); ++i) {
        if (s.slots[i]) continue;
        auto t = std::make_shared<Ticket>();
        t->slot = i;
        t->options = options;
        auto client = std::unique_ptr<Stream>(new Stream(shared_, t));
        s.slots[i] = t;
        ++s.stats.active;
        ++s.stats.opened;
        s.stats.reused += s.used[i];
        s.used[i] = true;
        return client;
    }
    return {};
}
Metrics Scheduler::metrics() const {
    std::lock_guard lock(shared_->mutex);
    return shared_->stats;
}
} // namespace voxstreamkit::batching
