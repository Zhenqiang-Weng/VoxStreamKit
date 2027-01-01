#pragma once

#include "audio.hpp"
#include <memory>
#include <string>

namespace voxstreamkit {

// A device implementation owns both callbacks, and must stop them before
// returning from stop(). AudioPorts outlives the device.
struct DuplexDevice {
    virtual ~DuplexDevice() = default;
    virtual void start() = 0;
    virtual void stop() noexcept = 0;
    virtual int error() const noexcept = 0;
};

#ifdef __APPLE__
struct AppleRoute {
    std::string input, output;
    bool virtual_input = false;
    bool voice_unit = false;
};

// Queries the default route without starting capture or requesting permission.
AppleRoute apple_route();
std::unique_ptr<DuplexDevice> make_apple_voice_device(AudioPorts& ports, bool agc = true);
#endif

} // namespace voxstreamkit
