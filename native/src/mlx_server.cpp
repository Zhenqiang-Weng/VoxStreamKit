#include "voxstreamkit/mlx.hpp"
#include "mlx_model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace voxstreamkit {
namespace {
using namespace batching;
using namespace asr;
constexpr unsigned rate = 16000;
constexpr unsigned capacity = 6 * window_size;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Lane {
    Options options;
    double power = 0;
    Sequence seq;
    std::optional<Round> round;
    std::vector<std::int16_t> pcm;
    Transcript last;
    std::uint64_t total = 0, number = 0, turn = 0;
    unsigned active = 0, quiet = 0;
    bool finishing = false, endpoint = false;
    Reply reply;
    Clock::time_point start;

    Lane() { pcm.reserve(window_size); }

    void clear_turn() {
        round.reset();
        seq.reset();
        pcm.clear();
        last = {};
        active = quiet = turn = 0;
    }

    void reset(Options config) {
        clear_turn();
        total = number = 0;
        reply = {};
        options = config;
        power = std::pow(10., config.silence_db / 10.) * 32768. * 32768.;
        seq.fusion = config.fusion_rounds;
        seq.previews = !seq.fusion;
    }

    bool silent(std::span<const std::int16_t> data) {
        bool idle = !turn;
        for (std::size_t pos = 0; pos < data.size(); pos += 320) {
            auto block = data.subspan(pos, std::min<std::size_t>(320, data.size() - pos));
            double sum = 0;
            for (auto x : block) sum += double(x) * x;
            if (sum >= power * (idle ? 1. : .25) * block.size()) {
                idle = false;
                quiet = 0;
            } else
                quiet += block.size();
        }
        return idle;
    }

    batching::Event event(bool final) const {
        batching::Event e;
        e.segment = number;
        e.end_ms = total / 16.;
        e.text = last.text;
        e.stable = final ? last.text : last.stable;
        e.final = final;
        if (options.silence_ms) e.turn_ms = turn / 16.;
        return e;
    }

    void begin(Qwen& model, const Input& input, StepStats& stats) {
        finishing = input.finish;
        reply = {};
        reply.done = finishing;
        if (input.pcm.empty() && !seq.approximate) {
            if (turn) reply.events.push_back(event(true));
            return;
        }
        if (active == capacity && !input.pcm.empty()) {
            auto then = Clock::now();
            auto e = event(true);
            e.text = e.stable = last.stable;
            int prepared = seq.prepared * 52;
            auto dropped = model.rollover(seq);
            stats.replayed += seq.replay * 52;
            e.handoff = Handoff{dropped, prepared, ms(then)};
            reply.events.push_back(std::move(e));
            active = 2 * window_size;
            ++number;
        }
        total += input.pcm.size();
        if (options.silence_ms && (!finishing || !turn) && silent(input.pcm)) {
            quiet = 0;
            auto idle = event(false);
            idle.idle = true;
            reply.events.push_back(std::move(idle));
            return;
        }
        active += input.pcm.size();
        turn += input.pcm.size();
        pcm.insert(pcm.end(), input.pcm.begin(), input.pcm.end());
        if (pcm.empty() || pcm.size() > window_size) throw std::logic_error("Invalid audio window");
        endpoint = !finishing && options.silence_ms && quiet >= unsigned(options.silence_ms) * 16;
        bool final = endpoint || finishing;
        start = Clock::now();
        round.emplace(seq, pcm, final || turn % rate == 0, final);
    }

    void publish(Work& work, const Qwen& model) {
        if (round) {
            work.heavy = round->confirm || active == 2 * window_size + samples;
            if (!round->result) return;
            last = std::move(*round->result);
            auto e = event(round->final);
            e.limited = last.limited;
            e.replayed_audio = round->replayed;
            e.retry_tokens = round->retry_tokens;
            e.retry_accepted = round->retry_accepted;
            e.compute_ms = ms(start);
            e.endpoint = endpoint;
            reply.events.push_back(std::move(e));
            round.reset();
            if (endpoint) {
                ++number;
                clear_turn();
            } else if (pcm.size() == window_size) {
                pcm.clear();
                work.prepare = !finishing && active >= capacity - window_size;
            }
        }
        work.rollover_due = active == capacity;
        work.next_heavy = (turn + samples) % rate == 0 || work.rollover_due;
        // At rollover the lexical cut and any missing prebuild are unknown
        // until begin(). Keep that case on the conservative path.
        if (!finishing && !work.rollover_due)
            work.next_rows = model.next_rows(seq, unsigned(pcm.size() + samples), work.next_heavy);
        work.reply = std::move(reply);
    }
};

class Resident final : public Processor {
    std::shared_ptr<MlxSchedule> schedule_;
    Qwen model_;
    std::vector<std::unique_ptr<Lane>> slots_;

public:
    Resident(const std::filesystem::path& dir, const std::string& language, bool m4, Config config,
             std::shared_ptr<MlxSchedule> schedule, std::shared_ptr<MlxCounters> counters)
        : schedule_(std::move(schedule)), model_(dir, language, m4), slots_(config.max_sessions) {
        // Warm up before accepting connections. Each vector width uses
        // a different Metal specialization. Also exercise mixed rows so
        // the first staggered arrival is not a new graph for the backend.
        auto count = std::min({4u, config.max_batch, config.max_sessions});
        if (!count) throw std::invalid_argument("Empty processor capacity");
        reset(0, {});
        model_.prime(slots_[0]->seq.cache);
        Input silent{std::vector<std::int16_t>(samples), false};
        for (unsigned n = 1; n <= count; ++n) {
            std::vector<Work> jobs;
            for (unsigned i = 0; i < n; ++i) {
                reset(i, {});
                jobs.push_back({i, &silent, {}});
            }
            step(jobs);
            std::erase_if(jobs, [](auto& j) { return j.reply.has_value(); });
            for (auto& j : jobs) j.input = nullptr;
            if (n == 1 && count > 1) {
                reset(1, {});
                jobs.push_back({1, &silent, {}});
            }
            while (!jobs.empty()) {
                step(jobs);
                std::erase_if(jobs, [](auto& j) { return j.reply.has_value(); });
                for (auto& j : jobs) j.input = nullptr;
            }
        }
        for (unsigned i = 0; i < count; ++i) release(i);
        // Keep the observed projections, wraps and growth client-only.
        model_.counters(std::move(counters));
    }
    void reset(unsigned slot, const Options& options) override {
        auto& lane = slots_.at(slot);
        if (!lane) lane = std::make_unique<Lane>();
        lane->reset(options);
    }
    void release(unsigned slot) override { slots_.at(slot)->reset({}); }

    StepStats step(std::span<Work> jobs) override {
        auto guard = schedule_->acquire(true);
        StepStats stats{};
        std::vector<Round*> rounds;
        for (auto& job : jobs) {
            auto& lane = *slots_.at(job.slot);
            if (job.input) lane.begin(model_, *job.input, stats);
            if (lane.round) {
                stats.encoder += lane.round->first;
                rounds.push_back(&*lane.round);
            }
        }
        stats.forward = rounds.size();
        stats.mixed = stats.encoder && stats.forward > stats.encoder;
        if (!rounds.empty()) stats.prefill_rows = model_.step(rounds);
        stats.long_mixed = stats.mixed && stats.prefill_rows >= long_prefill_rows;
        for (auto& job : jobs) slots_[job.slot]->publish(job, model_);
        return stats;
    }
    unsigned prepare(unsigned slot) override {
        auto& lane = *slots_.at(slot);
        if (lane.active < capacity - window_size) return 0;
        auto guard = schedule_->acquire(true);
        return model_.prepare(lane.seq, int(lane.active / window_size) - 4);
    }
};
} // namespace

std::unique_ptr<batching::Processor> mlx_processor(const std::filesystem::path& directory,
                                                   const std::string& language, bool m4,
                                                   batching::Config config,
                                                   std::shared_ptr<MlxSchedule> schedule,
                                                   std::shared_ptr<MlxCounters> counters) {
    if (!schedule) schedule = std::make_shared<MlxSchedule>();
    if (!mlx::core::is_available(mlx::core::Device::gpu))
        throw std::runtime_error("Metal device unavailable");
    return std::make_unique<Resident>(directory, language, m4, config, std::move(schedule),
                                      std::move(counters));
}
} // namespace voxstreamkit
