#pragma once

#include "session.hpp"

namespace voxstreamkit {

#ifdef __APPLE__
// The built-in transport accepts loopback connections only. Devices and
// offline tests can instead supply their own in-process implementations.
struct LocalService : Recognizer, Translator, Synthesizer {
    void cancel() noexcept override = 0;
};
std::unique_ptr<LocalService> local_service(unsigned port);
bool request_microphone();
#endif

} // namespace voxstreamkit
