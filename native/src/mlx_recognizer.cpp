#include "voxstreamkit/mlx.hpp"
#include "mlx_model.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>

namespace voxstreamkit {
namespace {
using namespace asr;
using Clock = std::chrono::steady_clock;

class NativeRecognizer final : public Recognizer {
    static constexpr unsigned chunk = speech_rate / 5;
    static constexpr unsigned window = window_size;
    static constexpr unsigned segment = 6 * window;
    std::filesystem::path directory_;
    std::string language_;
    bool m4_;
    std::shared_ptr<MlxSchedule> schedule_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::int16_t> input_;
    bool cancelled_ = false, finished_ = false, hello_ = false, drained_ = false;
    std::unique_ptr<Qwen> model_;
    std::uint64_t total_ = 0;
    unsigned number_ = 0, release_ = 0, quiet_ = 0, active_ = 0;
    std::vector<std::int16_t> pcm_;
    Transcript previous_;

    bool silent(std::span<const std::int16_t> block) {
        bool idle = active_ == 0;
        constexpr double start = 1.584893192461114e-5 * 32768 * 32768;
        while (!block.empty()) {
            auto count = std::min<std::size_t>(block.size(), speech_frames);
            double power = 0;
            for (auto x : block.first(count)) power += double(x) * x;
            if (power >= start * (idle ? 1 : .25) * count) {
                idle = false;
                quiet_ = 0;
            } else
                quiet_ = std::min(quiet_ + unsigned(count), 10 * speech_rate);
            block = block.subspan(count);
        }
        return idle;
    }

public:
    NativeRecognizer(const std::filesystem::path& dir, const std::string& language, bool m4,
                     std::shared_ptr<MlxSchedule> schedule)
        : directory_(dir), language_(language), m4_(m4), schedule_(std::move(schedule)) {
        pcm_.reserve(window);
    }

    void open(unsigned silence_ms) override {
        std::lock_guard lock(mutex_);
        if (cancelled_ || (model_ && !drained_))
            throw std::logic_error("Recognizer must finish before another conversation");
        if (silence_ms && (silence_ms < 400 || silence_ms > 10000))
            throw std::invalid_argument("Invalid silence duration");
        release_ = silence_ms * (speech_rate / 1000);
        if (!mx::is_available(mx::Device::gpu))
            throw std::runtime_error("Metal device unavailable");
        if (!model_) {
            model_ = std::make_unique<Qwen>(directory_, language_, m4_);
            // Prime GPU pipelines before the first input deadline.
            std::vector<std::int16_t> silent(chunk);
            model_->update(silent, false, false);
        }
        model_->reset();
        previous_ = {};
        pcm_.clear();
        input_.clear();
        total_ = number_ = quiet_ = active_ = 0;
        finished_ = drained_ = false;
        hello_ = true;
    }

    void send(std::span<const std::int16_t> block) override {
        std::lock_guard lock(mutex_);
        if (cancelled_ || finished_) throw std::logic_error("ASR input closed");
        if (input_.size() + block.size() > 2 * speech_rate)
            throw std::runtime_error("ASR more than 2 seconds behind input");
        input_.insert(input_.end(), block.begin(), block.end());
        ready_.notify_one();
    }

    void finish() override {
        std::lock_guard lock(mutex_);
        finished_ = true;
        ready_.notify_one();
    }

    void cancel() noexcept override {
        std::lock_guard lock(mutex_);
        cancelled_ = true;
        ready_.notify_all();
    }

    Recognition receive() override {
        Recognition event;
        if (hello_) {
            hello_ = false;
            event.type = Recognition::Type::ready;
            return event;
        }
        std::vector<std::int16_t> block;
        bool last;
        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, [&] { return cancelled_ || finished_ || input_.size() >= chunk; });
            if (cancelled_) throw std::runtime_error("Cancelled");
            if (active_ == segment && !input_.empty()) {
                lock.unlock();
                model_->rollover();
                event.type = Recognition::Type::final;
                event.segment = number_++;
                event.end_ms = total_ * 1000 / speech_rate;
                event.text = event.stable = previous_.stable;
                event.limit_hit = previous_.limited;
                event.handoff = true;
                active_ = 2 * window;
                return event;
            }
            auto end = input_.begin() + std::min<std::size_t>(chunk, input_.size());
            block.assign(input_.begin(), end);
            input_.erase(input_.begin(), end);
            last = finished_ && input_.empty();
        }
        auto start = Clock::now();
        total_ += block.size();
        event.segment = number_;
        event.end_ms = total_ * 1000 / speech_rate;
        if (block.empty() && active_ == 0) {
            std::lock_guard lock(mutex_);
            drained_ = true;
            event.type = Recognition::Type::done;
            return event;
        }
        if (release_ && silent(block)) {
            event.idle = true;
            return event;
        }
        active_ += block.size();
        bool final = last || (release_ && quiet_ >= release_);
        if (!block.empty()) {
            pcm_.insert(pcm_.end(), block.begin(), block.end());
            auto slot = schedule_->acquire(true);
            event.schedule_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            previous_ = model_->update(pcm_, final || active_ % speech_rate == 0, final);
            if (pcm_.size() == window) pcm_.clear();
            event.compute_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        event.text = previous_.text;
        event.stable = final ? event.text : previous_.stable;
        event.limit_hit = previous_.limited;
        if (final) {
            event.type = Recognition::Type::final;
            ++number_;
            active_ = quiet_ = 0;
            previous_ = {};
            pcm_.clear();
            model_->reset();
        }
        return event;
    }
};
} // namespace

std::unique_lock<std::mutex> MlxSchedule::acquire(bool recognition) {
    if (recognition) {
        ++waiting_;
        std::unique_lock lock(lane_);
        --waiting_;
        waiting_.notify_all();
        return lock;
    }
    for (;;) {
        if (auto count = waiting_.load()) waiting_.wait(count);
        std::unique_lock lock(lane_);
        if (!waiting_.load()) return lock;
    }
}

void configure_mlx(unsigned cache_mib, unsigned wired_mib) {
    constexpr std::size_t mib = 1024 * 1024;
    mlx::core::set_cache_limit(cache_mib * mib);
    if (wired_mib) mlx::core::set_wired_limit(wired_mib * mib);
}

MlxMemory mlx_memory() {
    namespace mx = mlx::core;
    return {mx::get_active_memory(), mx::get_cache_memory(), mx::get_peak_memory()};
}

std::unique_ptr<Recognizer> mlx_recognizer(const std::filesystem::path& directory,
                                           const std::string& language, bool m4,
                                           std::shared_ptr<MlxSchedule> schedule) {
    if (!schedule) schedule = std::make_shared<MlxSchedule>();
    return std::make_unique<NativeRecognizer>(directory, language, m4, std::move(schedule));
}
} // namespace voxstreamkit
