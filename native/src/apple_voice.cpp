#include "voxstreamkit/device.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace voxstreamkit {
namespace {

void check(OSStatus status, const char* operation) {
    if (status != noErr)
        throw std::runtime_error(std::string(operation) + " failed (OSStatus " +
                                 std::to_string(status) + ")");
}

AudioComponent voice_component() {
    AudioComponentDescription description{kAudioUnitType_Output,
                                          kAudioUnitSubType_VoiceProcessingIO,
                                          kAudioUnitManufacturer_Apple, 0, 0};
    return AudioComponentFindNext(nullptr, &description);
}

template <class Value> Value property(AudioObjectID object, AudioObjectPropertySelector selector) {
    AudioObjectPropertyAddress address{selector, kAudioObjectPropertyScopeGlobal,
                                       kAudioObjectPropertyElementMain};
    Value value{};
    UInt32 size = sizeof(value);
    if (AudioObjectGetPropertyData(object, &address, 0, nullptr, &size, &value)) return {};
    return value;
}

std::string device_name(AudioObjectID id) {
    if (!id) return {};
    auto text = property<CFStringRef>(id, kAudioObjectPropertyName);
    if (!text) return {};
    char buf[1024] = {};
    if (!CFStringGetCString(text, buf, sizeof(buf), kCFStringEncodingUTF8)) buf[0] = 0;
    CFRelease(text);
    return buf;
}

class VoiceDevice final : public DuplexDevice {
    AudioPorts& ports_;
    bool agc_;
    AudioUnit unit_ = nullptr;
    bool initialized_ = false;
    std::vector<float> scratch_;
    std::atomic<OSStatus> error_{0};

    template <class Value>
    void set(AudioUnitPropertyID key, AudioUnitScope scope, AudioUnitElement element,
             const Value& value, const char* operation) {
        check(AudioUnitSetProperty(unit_, key, scope, element, &value, sizeof(value)), operation);
    }

    static OSStatus render(void* ctx, AudioUnitRenderActionFlags* flags, const AudioTimeStamp*,
                           UInt32, UInt32 frames, AudioBufferList* io) {
        auto& self = *static_cast<VoiceDevice*>(ctx);
        if (!io || io->mNumberBuffers != 1 || !io->mBuffers[0].mData ||
            io->mBuffers[0].mDataByteSize < frames * sizeof(float)) {
            self.error_.store(kAudio_ParamError);
            return kAudio_ParamError;
        }
        auto* samples = static_cast<float*>(io->mBuffers[0].mData);
        if (!self.ports_.render({samples, frames}))
            *flags |= kAudioUnitRenderAction_OutputIsSilence;
        return noErr;
    }

    static OSStatus capture(void* ctx, AudioUnitRenderActionFlags* flags,
                            const AudioTimeStamp* time, UInt32, UInt32 frames, AudioBufferList*) {
        auto& self = *static_cast<VoiceDevice*>(ctx);
        if (frames > self.scratch_.size()) {
            self.error_.store(kAudioUnitErr_TooManyFramesToProcess);
            return kAudioUnitErr_TooManyFramesToProcess;
        }
        AudioBufferList io{};
        io.mNumberBuffers = 1;
        io.mBuffers[0] = {1, static_cast<UInt32>(frames * sizeof(float)), self.scratch_.data()};
        OSStatus status = AudioUnitRender(self.unit_, flags, time, 1, frames, &io);
        if (status) {
            self.error_.store(status);
            return status;
        }
        if ((*flags & kAudioUnitRenderAction_OutputIsSilence) != 0)
            std::fill_n(self.scratch_.data(), frames, 0.f);
        self.ports_.capture({self.scratch_.data(), frames});
        return noErr;
    }

public:
    VoiceDevice(AudioPorts& ports, bool agc) : ports_(ports), agc_(agc) {}
    ~VoiceDevice() override { stop(); }
    int error() const noexcept override { return error_.load(); }

    void start() override {
        if (unit_) throw std::logic_error("Voice unit already started");
        auto component = voice_component();
        if (!component) throw std::runtime_error("VoiceProcessingIO unavailable");
        error_.store(0);
        check(AudioComponentInstanceNew(component, &unit_), "Open voice unit");
        try {
            set(kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, UInt32(1), "Input");
            set(kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, UInt32(1), "Output");
            AudioStreamBasicDescription format{};
            format.mSampleRate = device_rate;
            format.mFormatID = kAudioFormatLinearPCM;
            format.mFormatFlags = AudioFormatFlags(kAudioFormatFlagsNativeFloatPacked) |
                                  kAudioFormatFlagIsNonInterleaved;
            format.mBytesPerPacket = format.mBytesPerFrame = sizeof(float);
            format.mFramesPerPacket = format.mChannelsPerFrame = 1;
            format.mBitsPerChannel = 32;
            set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, format,
                "Capture format");
            set(kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, format, "Render format");
            // VPIO uses its own far-end render stream. No microphone loopback
            // and no software filter stacked on the OS voice processor.
            set(kAUVoiceIOProperty_BypassVoiceProcessing, kAudioUnitScope_Global, 1, UInt32(0),
                "Enable voice processing");
            set(kAUVoiceIOProperty_VoiceProcessingEnableAGC, kAudioUnitScope_Global, 1,
                UInt32(agc_), "Set automatic gain");
            set(kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0,
                AURenderCallbackStruct{render, this}, "Render callback");
            set(kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 1,
                AURenderCallbackStruct{capture, this}, "Capture callback");
            check(AudioUnitInitialize(unit_), "Initialize voice unit");
            initialized_ = true;
            UInt32 frames = 0, size = sizeof(frames);
            check(AudioUnitGetProperty(unit_, kAudioUnitProperty_MaximumFramesPerSlice,
                                       kAudioUnitScope_Global, 0, &frames, &size),
                  "Maximum slice");
            if (!frames || frames > device_rate) throw std::runtime_error("Invalid audio slice");
            scratch_.resize(std::max<UInt32>(frames, 4096));
            check(AudioOutputUnitStart(unit_), "Start voice unit");
        } catch (...) {
            stop();
            throw;
        }
    }

    void stop() noexcept override {
        if (!unit_) return;
        if (initialized_) {
            AudioOutputUnitStop(unit_);
            AudioUnitUninitialize(unit_);
        }
        AudioComponentInstanceDispose(unit_);
        initialized_ = false;
        unit_ = nullptr;
    }
};
} // namespace

AppleRoute apple_route() {
    auto input =
        property<AudioDeviceID>(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice);
    auto output = property<AudioDeviceID>(kAudioObjectSystemObject,
                                          kAudioHardwarePropertyDefaultOutputDevice);
    auto transport = input ? property<UInt32>(input, kAudioDevicePropertyTransportType) : 0;
    return {device_name(input), device_name(output), transport == kAudioDeviceTransportTypeVirtual,
            voice_component() != nullptr};
}

std::unique_ptr<DuplexDevice> make_apple_voice_device(AudioPorts& ports, bool agc) {
    return std::make_unique<VoiceDevice>(ports, agc);
}
} // namespace voxstreamkit
