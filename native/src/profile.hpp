#pragma once

#include <chrono>
#include <cstdlib>
#include <cstdio>

namespace voxstreamkit {
class LoadTimes {
    using Clock = std::chrono::steady_clock;
    Clock::time_point previous_ = Clock::now();

public:
    void mark(const char* operation) {
        if (!std::getenv("VOX_NATIVE_PROFILE")) return;
        auto now = Clock::now();
        auto ms = std::chrono::duration<double, std::milli>(now - previous_).count();
        std::fprintf(stderr, "%s %.2f ms\n", operation, ms);
        previous_ = now;
    }
};
} // namespace voxstreamkit
