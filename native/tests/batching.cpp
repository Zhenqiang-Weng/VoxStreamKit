#include "voxstreamkit/batching.hpp"

#include <array>
#include <atomic>
#include <future>
#include <iostream>
#include <latch>
#include <stdexcept>
#include <thread>

using namespace voxstreamkit::batching;
using namespace std::chrono_literals;
namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
Input frame(int value) {
    return {std::vector<std::int16_t>(samples, value), false};
}

struct Probe {
    std::latch entered{1}, unlock{1};
    std::atomic<unsigned> loads{0}, resets{0}, releases{0};
};
struct TestProcessor final : Processor {
    Probe& probe;
    std::array<int, 8> value{};
    std::array<bool, 8> pending{};
    std::thread::id owner = std::this_thread::get_id();

    explicit TestProcessor(Probe& p) : probe(p) { ++probe.loads; }
    void reset(unsigned i, const Options&) override {
        check(owner == std::this_thread::get_id(), "wrong reset thread");
        value[i] = 0;
        pending[i] = false;
        ++probe.resets;
    }
    void release(unsigned) override { ++probe.releases; }
    StepStats step(std::span<Work> jobs) override {
        check(owner == std::this_thread::get_id(), "wrong compute thread");
        StepStats stats{};
        for (auto& j : jobs) {
            auto i = j.slot;
            if (j.input) {
                check(!pending.at(i), "overlapping chunks on one stream");
                if (j.input->finish) {
                    j.reply = Reply{{}, true, {}};
                    continue;
                }
                ++stats.encoder;
                value[i] += j.input->pcm.front();
                if (value[i] == 7) {
                    probe.entered.count_down();
                    probe.unlock.wait();
                }
                if (value[i] == -1) throw std::runtime_error("injected batch failure");
                pending[i] = true;
            } else {
                check(pending[i], "spurious continuation");
                pending[i] = false;
                Event e;
                e.text = std::to_string(value[i]);
                j.reply = Reply{{e}, false, {}};
            }
            ++stats.forward;
        }
        stats.mixed = stats.forward > stats.encoder && stats.encoder;
        return stats;
    }
};

void admission_and_mixing() {
    Probe p;
    Scheduler service({2, 2, 0, false, true}, [&] { return std::make_unique<TestProcessor>(p); });
    auto a = service.open();
    check(a->submit(frame(7)), "input rejected");
    p.entered.wait();
    auto b = service.open();
    check(b && !service.open(), "admission overflow");
    check(b->submit(frame(2)) && a->submit(frame(1)), "second input rejected");
    p.unlock.count_down();
    auto first = a->receive();
    check(first && first->events[0].text == "7", "result out of order");
    check(first->timing && first->timing->continuations == 1 && first->timing->mixed == 1 &&
              first->timing->received <= first->timing->submitted &&
              first->timing->submitted <= first->timing->started &&
              first->timing->started <= first->timing->finished,
          "misattributed mixed-step timing");
    check(b->receive()->events[0].text == "2", "crossed stream");
    check(a->receive()->events[0].text == "8", "lost continuation");
    check(a->submit({{}, true}) && !a->submit(frame(1)), "accepted audio after finish");
    check(a->receive()->done && !a->receive(), "bad finish");
    auto metrics = service.metrics();
    check(metrics.mixed && metrics.forward[2] && p.loads == 1, "no shared forward");
}

// Put a new prompt on the ready list while the old lane is inside
// forward(). No elapsed-time guesses are needed to force this collision.
struct Collision final : Processor {
    Probe& probe;
    unsigned rows, remaining;
    Collision(Probe& p, unsigned n, unsigned steps) : probe(p), rows(n), remaining(steps) {}
    void reset(unsigned, const Options&) override {}
    void release(unsigned) override {}
    StepStats step(std::span<Work> jobs) override {
        StepStats stats{};
        for (auto& job : jobs) {
            ++stats.forward;
            if (job.input) {
                ++stats.encoder;
                if (!job.slot) {
                    probe.entered.count_down();
                    probe.unlock.wait();
                    continue;
                }
                job.next_rows = rows;
            } else if (--remaining) {
                continue;
            }
            job.reply.emplace();
        }
        stats.mixed = stats.encoder && stats.encoder < stats.forward;
        return stats;
    }
};

Metrics collision(unsigned rows, unsigned arrivals, unsigned steps, bool protect = true) {
    Probe p;
    Scheduler service({4, 4, 0, protect},
                      [&] { return std::make_unique<Collision>(p, rows, steps); });
    auto active = service.open();
    std::vector<std::unique_ptr<Stream>> incoming;
    for (unsigned i = 0; i < arrivals; ++i) {
        auto b = service.open();
        check(b->submit(frame(1)) && b->receive().has_value(), "missing row hint");
        incoming.push_back(std::move(b));
    }
    active->submit(frame(1));
    p.entered.wait();
    for (auto& b : incoming) b->submit(frame(2));
    p.unlock.count_down();
    check(active->receive().has_value(), "lost old continuation");
    for (auto& b : incoming) check(b->receive().has_value(), "starved new input");
    return service.metrics();
}

void protect_continuations() {
    auto long_fill = collision(long_prefill_rows, 1, 2);
    check(long_fill.protected_steps == 2 && !long_fill.mixed, "long prefill blocked old decode");
    auto together = collision(long_prefill_rows / 2, 2, 2);
    check(together.protected_steps == 2 && together.encoder[2], "missed a combined long prompt");
    check(collision(16, 2, 1).mixed == 1, "two small previews overprotected");
    check(collision(400, 1, 1).mixed == 1, "delayed an input with no spare time");
    check(collision(long_prefill_rows, 1, 1, false).mixed == 1, "disabled guard used");
    auto bounded = collision(long_prefill_rows, 1, 10);
    check(bounded.mixed == 1 && bounded.protected_steps <= 7, "unbounded decode priority");
}

void stalled_consumer() {
    Probe p;
    Scheduler service({2, 2, 0}, [&] { return std::make_unique<TestProcessor>(p); });
    auto blocked = service.open();
    // Exactly eight completed replies plus eight queued inputs. Do not
    // receive any of them. The 17th input must block only this producer.
    for (int i = 0; i < 16; ++i) check(blocked->submit(frame(2)), "short queue");
    auto pending = std::async(std::launch::async, [&] { return blocked->submit(frame(2)); });
    auto other = service.open();
    check(other->submit(frame(42)), "peer denied");
    check(other->receive()->events[0].text == "42", "stalled consumer blocked peer");
    check(pending.wait_for(10ms) == std::future_status::timeout, "unbounded output queue");
    auto waiting = std::async(std::launch::async, [&] { return other->receive(); });
    other->cancel();
    check(!waiting.get(), "cancel did not release consumer");
    blocked->cancel();
    check(!pending.get(), "cancel did not release blocked producer");
    check(!service.metrics().active, "stalled ticket retained");
}

void cancel_inflight() {
    Probe p;
    Scheduler service({1, 1, 1}, [&] { return std::make_unique<TestProcessor>(p); });
    auto old = service.open();
    old->submit(frame(7));
    p.entered.wait();
    for (int i = 0; i < 8; ++i) check(old->submit(frame(3)), "queue too short");
    auto blocked = std::async(std::launch::async, [&] { return old->submit(frame(3)); });
    check(blocked.wait_for(10ms) == std::future_status::timeout, "unbounded input queue");
    old->cancel();
    check(!blocked.get() && !old->receive(), "cancel did not wake producer/consumer");
    auto fresh = service.open();
    check(fresh->submit(frame(2)), "reuse failed");
    p.unlock.count_down();
    check(fresh->receive()->events[0].text == "2", "stale reply or stale cache after cancellation");
    check(p.loads == 1 && p.resets == 2 && p.releases == 1 && service.metrics().reused == 1,
          "slot lifetime");
    fresh->cancel();
    fresh->cancel();
    check(!service.metrics().active, "leaked slot");
}

void failures() {
    bool failed = false;
    try {
        Scheduler broken({},
                         []() -> std::unique_ptr<Processor> { throw std::runtime_error("load"); });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed, "startup failure hidden");
    Probe p;
    std::unique_ptr<Stream> stream;
    {
        Scheduler service({}, [&] { return std::make_unique<TestProcessor>(p); });
        for (Options options : {Options{1}, Options{0, -81}, Options{0, -48, 2}}) {
            failed = false;
            try {
                service.open(options);
            } catch (const std::invalid_argument&) {
                failed = true;
            }
            check(failed, "invalid session config accepted");
        }
        stream = service.open();
        stream->submit(frame(-1));
        auto reply = stream->receive();
        check(reply && !reply->error.empty() && !stream->receive(), "bad error propagation");
        stream.reset();
        stream = service.open();
        stream->submit(frame(4));
        check(stream->receive()->events[0].text == "4", "failed to recover");
    }
    check(!stream->receive() && !stream->submit(frame(1)), "dangling stream on shutdown");
}

void churn() {
    Probe p;
    Scheduler service({8, 4, 0}, [&] { return std::make_unique<TestProcessor>(p); });
    std::vector<std::thread> producers;
    for (int lane = 0; lane < 8; ++lane)
        producers.emplace_back([&, lane] {
            for (int i = 0; i < 80; ++i) {
                auto stream = service.open();
                check(bool(stream), "lost admission");
                auto tag = lane + 10;
                stream->submit(frame(tag));
                if (i % 3 == 0) continue;
                stream->submit(frame(1));
                check(stream->receive()->events[0].text == std::to_string(tag), "isolated state");
                check(stream->receive()->events[0].text == std::to_string(tag + 1),
                      "ordered state");
            }
        });
    for (auto& t : producers) t.join();
    auto m = service.metrics();
    check(!m.active && !m.failures && m.opened == 640 && p.loads == 1, "churn failure");
}
} // namespace
int main() {
    admission_and_mixing();
    protect_continuations();
    stalled_consumer();
    cancel_inflight();
    failures();
    churn();
    std::cout << "Native scheduler checks passed\n";
}
