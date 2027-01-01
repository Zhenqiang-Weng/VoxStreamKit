#include "voxstreamkit/audio.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <thread>

using namespace voxstreamkit;

namespace {
void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template <class F> void rejects(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid_argument");
}

void queue() {
    rejects([] { SampleQueue q(0); });
    SampleQueue q(5);
    const std::array<float, 6> data{1, 2, 3, 4, 5, 6};
    std::array<float, 6> buf{};
    require(q.write(data) == 5 && q.write(data) == 0, "overwrite");
    require(q.read(std::span(buf).first(3)) == 3 && buf[2] == 3, "partial");
    require(q.write(data) == 3 && q.pending() == 5, "wrap");
    require(q.read(buf) == 5 && buf == std::array<float, 6>{4, 5, 1, 2, 3, 0}, "FIFO");
    require(q.consumed() == q.written() && !q.pending(), "drain");

    SampleQueue concurrent(123);
    constexpr unsigned size = 300000;
    std::thread producer([&] {
        std::array<float, 37> block{};
        for (unsigned i = 0; i < size;) {
            for (unsigned j = 0; j < block.size(); ++j) block[j] = float(i + j);
            i += concurrent.write(
                std::span(block).first(std::min<std::size_t>(size - i, block.size())));
        }
    });
    bool same = true;
    for (unsigned i = 0; i < size;) {
        auto count = concurrent.read(buf);
        for (unsigned j = 0; j < count; ++j) {
            if (buf[j] != float(i)) same = false;
            ++i;
        }
    }
    producer.join();
    require(same && concurrent.pending() == 0, "SPSC order");
}

void ports() {
    rejects([] { AudioPorts bad(100, 100, 101); });
    AudioPorts p(20, 100, 40);
    std::array<float, device_frames> a{}, b{};
    a.fill(.25f);
    p.capture(a);
    p.capture(a);
    require(p.dropped() == a.size() && p.receive(b) == b.size() && a == b, "capture");
    p.close_input();
    p.capture(a);
    require(!p.captured() && p.dropped() == a.size(), "closed input");
    require(p.play(a) == a.size() && p.render(b) == 0 && b[0] == 0, "preroll");
    p.finish_phrase();
    require(p.render(b) == b.size() && b == a && !p.queued(), "flush");
    require(!p.render(b) && !p.underruns(), "natural end");
    p.play(a);
    p.play(a);
    require(p.render(b) == a.size() && p.render(b) == a.size() && !p.render(b), "render");
    require(p.underruns() == 1, "underflow");
    p.play(std::span(a).first(5));
    p.finish_phrase();
    require(p.render(b) == 5 && b[4] == a[4] && b[5] == 0 && b.back() == 0, "short drain");
}

void capture() {
    rejects([] { Capture bad(44100); });
    rejects([] { Capture bad(16000, nullptr, 200); });
    Capture c(speech_rate, nullptr, 400);
    std::array<float, speech_frames> speech{}, zero{};
    speech.fill(.01f);
    auto initial = c.process(zero);
    require(!initial.voiced && !initial.endpoint && initial.end_sample == 320, "leading silence");
    require(c.process(speech).voiced, "speech");
    speech.fill(.003f);
    require(c.process(speech).voiced, "hysteresis");
    for (int i = 1; i <= 25; ++i) {
        auto p = c.process(zero);
        require(!p.voiced && p.endpoint == (i == 20), "single endpoint");
        require(p.end_sample == (i + 3) * speech_frames, "audio clock");
    }
    require(!c.process(speech).voiced, "threshold reset");
    speech[0] = 2;
    speech[1] = -2;
    speech[2] = std::numeric_limits<float>::quiet_NaN();
    auto end = c.process(std::span(speech).first(3));
    require(end.pcm[0] == 32767 && end.pcm[1] == -32768 && end.pcm[2] == 0, "PCM clamp");
    rejects([&] { c.process(zero); });
    c.reset();
    require(c.process(zero).end_sample == speech_frames, "reset");
    rejects([&] { c.process(zero, zero); });
    NlmsEcho echo;
    Capture filter(speech_rate, &echo);
    rejects([&] { filter.process(zero); });
    rejects([] { NlmsEcho bad(0, 0); });
}

double tone(double hz) {
    Capture c;
    std::array<float, device_frames> buf{};
    double energy = 0;
    for (unsigned block = 0; block < 5; ++block) {
        for (unsigned i = 0; i < buf.size(); ++i)
            buf[i] = .5f * std::sin(2 * std::numbers::pi * hz * (block * device_frames + i) /
                                    device_rate);
        auto p = c.process(buf);
        if (block)
            for (auto s : p.pcm) energy += double(s) * s;
    }
    require(c.process(std::span(buf).first(100)).count == 34, "fractional tail");
    return energy / (4 * speech_frames * 32768. * 32768.);
}

void echo_test() {
    NlmsEcho filter(0, 60);
    constexpr unsigned n = speech_frames;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> random(-.22f, .22f);
    std::vector<float> reference(150 * n);
    for (auto& s : reference) s = random(rng);
    double baseline = 0, filtered = 0, local = 0, mixed = 0, recovered = 0;
    for (unsigned k = 0; k < 150; ++k) {
        std::array<float, n> mic{}, near{};
        for (unsigned i = 0; i < n; ++i) {
            auto j = k * n + i;
            if (k >= 80 && k < 100) near[i] = random(rng) * .5f;
            mic[i] = near[i] + (j >= 421 ? reference[j - 421] * .27f : 0.f);
            if (k >= 50 && k < 80) baseline += mic[i] * mic[i];
        }
        filter.process(mic, std::span(reference).subspan(k * n, n));
        for (unsigned i = 0; i < n; ++i) {
            if (k >= 50 && k < 80) filtered += mic[i] * mic[i];
            if (k >= 80 && k < 100) {
                mixed += std::pow(mic[i] - near[i], 2);
                local += near[i] * near[i];
            }
            if (k >= 100 && k < 130) recovered += mic[i] * mic[i];
        }
    }
    std::cout << "echo ratio " << filtered / baseline << " overlap error " << mixed / local
              << " residual " << recovered / baseline << '\n';
    require(filtered < baseline * .001, "stationary echo");
    require(mixed < local * .01, "double talk");
    require(recovered < baseline * .01, "recovery");
    filter.reset();
}

// Begin with double talk so a failed initial estimate cannot permanently
// disable cancellation. Later the output route moves, then goes silent at
// the microphone while the reference continues playing.
void moving_echo() {
    constexpr unsigned n = speech_frames;
    NlmsEcho echo(10, 60);
    std::mt19937 rng(5102);
    std::uniform_real_distribution<float> sample(-.25f, .25f);
    std::vector<float> ref(n * 160);
    for (auto& v : ref) v = sample(rng);
    double power[2]{}, residual[2]{}, injected = 0, local = 0, distortion = 0;
    for (unsigned k = 0; k < 160; ++k) {
        std::array<float, n> mic{}, near{};
        unsigned phase = k >= 75;
        unsigned lag = phase ? 909 : 513;
        bool score = (k >= 40 && k < 75) || (k >= 105 && k < 140);
        for (unsigned i = 0; i < n; ++i) {
            auto j = k * n + i;
            if (k < 25) near[i] = .55f * sample(rng);
            mic[i] = near[i] + (j >= lag && k < 140 ? ref[j - lag] * .23f : 0);
            if (score) power[phase] += mic[i] * mic[i];
        }
        echo.process(mic, std::span(ref).subspan(k * n, n));
        for (unsigned i = 0; i < n; ++i) {
            if (score) residual[phase] += mic[i] * mic[i];
            if (k >= 140) injected += mic[i] * mic[i];
            if (k < 25) {
                local += near[i] * near[i];
                distortion += std::pow(mic[i] - near[i], 2);
            }
        }
    }
    std::cout << "late lock " << residual[0] / power[0] << " new delay " << residual[1] / power[1]
              << " injected " << injected << '\n';
    require(distortion < local * .22, "local speech suppressed while acquiring");
    require(residual[0] < power[0] * .01, "failed to acquire after overlap");
    require(residual[1] < power[1] * .01, "failed to track new delay");
    require(injected < 1e-7, "echo injected on a disconnected path");
}
} // namespace

int main() try {
    queue();
    ports();
    capture();
    require(std::abs(tone(1000) - .125) < .001 && tone(10000) < 1e-6, "anti-alias");
    echo_test();
    moving_echo();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
