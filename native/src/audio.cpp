#include "voxstreamkit/audio.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace voxstreamkit {
namespace {

static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

std::size_t device_samples(unsigned ms) {
    if (ms > 60000) throw std::invalid_argument("Audio buffer exceeds 60 seconds");
    return device_rate / 1000 * ms;
}

// 7 kHz low-pass at 48 kHz. Keep the 1 ms group delay constant across packets.
constexpr auto make_filter = [] {
    std::array<float, 97> values{};
    double sum = 0;
    for (int i = 0; i < 97; ++i) {
        double x = std::numbers::pi * (i - 48);
        double sinc = i == 48 ? 7.0 / 24 : std::sin(x * 7 / 24) / x;
        double window = .42 + .5 * std::cos(x / 48) + .08 * std::cos(x / 24);
        values[i] = static_cast<float>(sinc * window);
        sum += values[i];
    }
    for (float& value : values) value = static_cast<float>(value / sum);
    return values;
};
const auto filter = make_filter();

float finite(float value) noexcept {
    return std::isfinite(value) ? std::clamp(value, -1.f, 1.f) : 0.f;
}

// Multiple independent accumulators avoid a long dependency chain on ARM.
float dot(const float* a, const float* b, std::size_t count) noexcept {
    float sums[8]{};
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8)
        for (int j = 0; j < 8; ++j) sums[j] += a[i + j] * b[i + j];
    float value = 0;
    for (float sum : sums) value += sum;
    for (; i < count; ++i) value += a[i] * b[i];
    return value;
}

} // namespace

SampleQueue::SampleQueue(std::size_t capacity) : samples_(capacity) {
    if (!capacity) throw std::invalid_argument("Empty audio queue");
}

std::size_t SampleQueue::write(std::span<const float> data) noexcept {
    auto w = tail_.load(std::memory_order_relaxed);
    auto free = capacity() - (w - head_.load(std::memory_order_acquire));
    auto n = std::min<std::size_t>(free, data.size());
    if (!n) return 0;
    auto i = w % capacity();
    auto first = std::min<std::size_t>(n, capacity() - i);
    std::copy_n(data.data(), first, samples_.data() + i);
    std::copy_n(data.data() + first, n - first, samples_.data());
    tail_.store(w + n, std::memory_order_release);
    return n;
}

std::size_t SampleQueue::read(std::span<float> out) noexcept {
    auto r = head_.load(std::memory_order_relaxed);
    auto n = std::min<std::size_t>(out.size(), tail_.load(std::memory_order_acquire) - r);
    if (!n) return 0;
    auto i = r % capacity();
    auto first = std::min<std::size_t>(n, capacity() - i);
    std::copy_n(samples_.data() + i, first, out.data());
    std::copy_n(samples_.data(), n - first, out.data() + first);
    head_.store(r + n, std::memory_order_release);
    return n;
}

std::size_t SampleQueue::pending() const noexcept {
    // A third observer may see a newer tail than the head snapshot.
    auto r = consumed();
    return std::min<std::size_t>(capacity(), written() - r);
}

AudioPorts::AudioPorts(unsigned capture_ms, unsigned playback_ms, unsigned preroll_ms)
    : input_(device_samples(capture_ms)), output_(device_samples(playback_ms)),
      preroll_(device_samples(preroll_ms)) {
    if (preroll_ > output_.capacity()) throw std::invalid_argument("Preroll exceeds queue");
}

void AudioPorts::capture(std::span<const float> mic) noexcept {
    if (!recording_.load(std::memory_order_relaxed)) return;
    auto lost = mic.size() - input_.write(mic);
    if (lost) dropped_.fetch_add(lost, std::memory_order_relaxed);
}

std::size_t AudioPorts::render(std::span<float> out) noexcept {
    const auto pending = output_.pending();
    const auto flushed = flushed_.load(std::memory_order_acquire);
    if (!playing_ && pending && (pending >= preroll_ || flushed > output_.consumed()))
        playing_ = true;
    const auto n = playing_ ? output_.read(out) : 0;
    if (n < out.size()) {
        std::fill(out.begin() + n, out.end(), 0.f);
        if (playing_ && output_.consumed() > flushed) underruns_.fetch_add(1);
        playing_ = false;
    }
    return n;
}

void AudioPorts::finish_phrase() noexcept {
    flushed_.store(output_.written(), std::memory_order_release);
}

Capture::Capture(unsigned rate, EchoCanceller* echo, unsigned silence_ms, float threshold_db)
    : rate_(rate), echo_(echo), release_(speech_rate / 1000 * std::uint64_t(silence_ms)),
      threshold_(std::pow(10.f, threshold_db / 10)) {
    if (rate != device_rate && rate != speech_rate)
        throw std::invalid_argument("Expected 48 or 16 kHz mono capture");
    if (!std::isfinite(threshold_db) || threshold_db < -80 || threshold_db > -20 ||
        (silence_ms && (silence_ms < 400 || silence_ms > 10000)))
        throw std::invalid_argument("Invalid silence parameters");
}

void Capture::reset() noexcept {
    near_ = {};
    far_ = {};
    end_ = quiet_ = 0;
    speaking_ = ended_ = false;
    if (echo_) echo_->reset();
}

void Capture::Decimator::convert(std::span<const float> in, std::span<float> out) {
    std::transform(in.begin(), in.end(), history.begin() + taps - 1, finite);
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = dot(history.data() + 3 * i, filter.data(), taps);
    if (in.size() == device_frames)
        std::copy_n(history.data() + device_frames, taps - 1, history.data());
}

Packet Capture::process(std::span<const float> mic, std::span<const float> reference) {
    if (ended_ || mic.empty() || mic.size() > frames())
        throw std::invalid_argument("Expected 20 ms capture or one final short packet");
    if ((echo_ && reference.size() != mic.size()) || (!echo_ && !reference.empty()))
        throw std::invalid_argument("Reference and canceller must be provided together");
    ended_ = mic.size() < frames();
    Packet out;
    const auto ratio = rate_ / speech_rate;
    out.count = static_cast<unsigned>((mic.size() + ratio - 1) / ratio);
    std::array<float, speech_frames> a, b;
    auto convert = [this](Decimator& state, auto input, auto output) {
        if (rate_ == speech_rate)
            std::transform(input.begin(), input.end(), output.begin(), finite);
        else
            state.convert(input, output);
    };
    auto near = std::span(a).first(out.count);
    convert(near_, mic, near);
    if (echo_) {
        auto far = std::span(b).first(out.count);
        convert(far_, reference, far);
        echo_->process(near, far);
    }
    float power = 0;
    for (unsigned i = 0; i < out.count; ++i) {
        float f = finite(a[i]);
        power += f * f;
        out.pcm[i] = static_cast<std::int16_t>(std::clamp(std::lrintf(f * 32768), -32768L, 32767L));
    }
    out.end_sample = (end_ += out.count);
    out.voiced = power >= out.count * threshold_ * (speaking_ ? .25f : 1.f);
    if (out.voiced) {
        speaking_ = true;
        quiet_ = 0;
    } else if (speaking_ && release_ && (quiet_ += out.count) >= release_) {
        out.endpoint = true;
        speaking_ = false;
    }
    return out;
}

NlmsEcho::NlmsEcho(unsigned delay_ms, unsigned tail_ms) {
    if (delay_ms > 1000 || !tail_ms || tail_ms > 256)
        throw std::invalid_argument("Invalid echo delay or filter length");
    weights_.resize(tail_ms * (speech_rate / 1000));
    candidate_.resize(weights_.size());
    history_.resize(2 * weights_.size());
    probe_.resize(weights_.size() + speech_frames);
    powers_.resize((tail_ms + packet_ms - 1) / packet_ms + 1);
    delay_.resize(delay_ms * (speech_rate / 1000));
}

void NlmsEcho::reset() noexcept {
    std::fill(weights_.begin(), weights_.end(), 0.f);
    std::fill(history_.begin(), history_.end(), 0.f);
    std::fill(delay_.begin(), delay_.end(), 0.f);
    std::fill(powers_.begin(), powers_.end(), 0.f);
    pos_ = delay_pos_ = power_pos_ = 0;
    probes_ = retry_in_ = 0;
    acquired_ = verifying_ = false;
    energy_ = prev_near_ = prev_far_ = prev_error_ = 0;
}

// The first far-end syllable can arrive before NLMS has converged. Seed
// only highly correlated taps, never silence the microphone by energy.
bool NlmsEcho::bootstrap(std::span<const float> mic, std::span<const float> far,
                         std::span<float> taps) noexcept {
    bool found = false;
    const auto n = weights_.size();
    std::array<float, speech_frames> residual;
    auto* x = probe_.data() + n;
    for (std::size_t i = 0; i < n; ++i) probe_[n - 1 - i] = history_[pos_ + i];
    for (std::size_t i = 0; i < mic.size(); ++i) {
        x[i] = far[i] - .92f * (i ? far[i - 1] : prev_far_);
        residual[i] = mic[i] - .92f * (i ? mic[i - 1] : prev_near_);
    }
    for (unsigned path = 0; path < 4; ++path) {
        float power = dot(residual.data(), residual.data(), mic.size());
        if (power < 1e-6f * mic.size()) break;
        float peak = .64f * power, gain = 0;
        std::size_t lag = 0;
        for (std::size_t i = 0; i < n; ++i) {
            float energy = dot(x - i, x - i, mic.size());
            if (energy < power) continue;
            float cross = dot(x - i, residual.data(), mic.size());
            if (cross * cross > peak * energy) {
                peak = cross * cross / energy;
                gain = cross / energy;
                lag = i;
            }
        }
        if (gain == 0) break;
        taps[lag] = gain;
        found = true;
        for (std::size_t i = 0; i < mic.size(); ++i) residual[i] -= gain * (x - lag)[i];
    }
    return found;
}

// Test the *previous* filter against the complete incoming block before
// adapting any coefficient. A quiet local speaker may still be much louder
// than the echo predicted at the microphone. Power at the speaker alone
// cannot distinguish that case from a louder room impulse response.
bool NlmsEcho::matches_path(std::span<const float> mic, std::span<const float> far,
                            std::span<const float> taps) noexcept {
    const auto n = weights_.size();
    const auto count = mic.size();
    auto* past = probe_.data() + count;
    std::copy_n(history_.data() + pos_, n, past);
    float y2 = 0, p2 = 0, cross = 0;
    for (std::size_t i = 0; i < count; ++i) {
        auto* window = past - (i + 1);
        *window = far[i] - .92f * (i ? far[i - 1] : prev_far_);
        const auto y = mic[i] - .92f * (i ? mic[i - 1] : prev_near_);
        const float predicted = dot(taps.data(), window, n);
        y2 += y * y;
        p2 += predicted * predicted;
        cross += predicted * y;
    }
    return p2 > 1e-8f * count && cross > 0 && cross * cross >= .85f * p2 * y2;
}

void NlmsEcho::process(std::span<float> mic, std::span<const float> reference) noexcept {
    if (mic.size() != reference.size() || mic.size() > speech_frames || mic.empty()) return;
    const std::size_t n = weights_.size();
    std::array<float, speech_frames> far;
    for (std::size_t i = 0; i < mic.size(); ++i) {
        float value = reference[i];
        if (!delay_.empty()) {
            std::swap(value, delay_[delay_pos_]);
            delay_pos_ = (delay_pos_ + 1) % delay_.size();
        }
        far[i] = value;
    }
    // Conservative block gate: freeze adaptation when the local speaker
    // dominates. Subtract the previously learned path even when frozen.
    const float x2 = dot(far.data(), far.data(), mic.size());
    const float y2 = dot(mic.data(), mic.data(), mic.size());
    // Compare with the loudest recent reference packet, since an echo can
    // arrive in the middle of a pause in the current speaker signal.
    powers_[power_pos_] = x2;
    power_pos_ = (power_pos_ + 1) % powers_.size();
    const float peak = *std::max_element(powers_.begin(), powers_.end());
    auto ref = std::span(far).first(mic.size());
    const bool possible = peak > 1e-6f * mic.size() && y2 < .65f * peak;
    bool adapt = possible && (!acquired_ || matches_path(mic, ref, weights_));
    const bool audible = possible && mic.size() == speech_frames && y2 > 1e-5f * mic.size();
    if (retry_in_) --retry_in_;
    if (verifying_) {
        // A changed route needs independent evidence in the next block.
        // Preserve the old path during double talk and uncorrelated noise.
        if (audible && !adapt && matches_path(mic, ref, candidate_)) {
            weights_.swap(candidate_);
            adapt = true;
            probes_ = retry_in_ = 0;
        }
        verifying_ = false;
    }
    if (audible && adapt && probes_ < 6) {
        if (bootstrap(mic, ref, weights_)) acquired_ = true;
        ++probes_;
    } else if (audible && !retry_in_ && (!adapt || !acquired_)) {
        // Retry even if the first syllables were obscured by a local voice.
        retry_in_ = 4;
        if (acquired_) {
            std::fill(candidate_.begin(), candidate_.end(), 0.f);
            verifying_ = bootstrap(mic, ref, candidate_);
        } else if (bootstrap(mic, ref, weights_)) {
            acquired_ = true;
            probes_ = 1;
        }
    }
    std::array<float, speech_frames> original;
    const bool guard = acquired_ && !adapt;
    if (guard) std::copy(mic.begin(), mic.end(), original.begin());
    constexpr float whitening = .92f;
    for (std::size_t i = 0; i < mic.size(); ++i) {
        const float x = far[i] - whitening * prev_far_;
        prev_far_ = far[i];
        const float y = mic[i] - whitening * prev_near_;
        prev_near_ = mic[i];
        pos_ = pos_ ? pos_ - 1 : n - 1;
        const float old = history_[pos_];
        energy_ = std::max(0., energy_ + double(x * x) - double(old * old));
        history_[pos_] = history_[pos_ + n] = x;
        const float* recent = history_.data() + pos_;
        const float error = y - dot(weights_.data(), recent, n);
        if (adapt && acquired_ && energy_ > .0001f) {
            const float gain = .65f * std::clamp(error, -.25f, .25f) / (energy_ + .001f);
            for (std::size_t k = 0; k < n; ++k) weights_[k] += gain * recent[k];
        }
        prev_error_ = finite(error + whitening * prev_error_);
        mic[i] = prev_error_;
    }
    // A muted microphone or a disconnected speaker must not create a
    // negative copy of the old echo. Keep updating history during bypass.
    if (guard && dot(mic.data(), mic.data(), mic.size()) > 2.f * y2) {
        std::copy_n(original.data(), mic.size(), mic.begin());
        prev_error_ = mic.back();
    }
}

} // namespace voxstreamkit
