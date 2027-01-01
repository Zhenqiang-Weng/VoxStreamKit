#include "voxstreamkit/apple.hpp"
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>

#include <bit>
#include <exception>
#include <mutex>
#include <stdexcept>

namespace {
using namespace voxstreamkit;

std::string string_from(NSString* value) {
    if (![value isKindOfClass:NSString.class]) throw std::runtime_error("Missing text in reply");
    return {value.UTF8String, [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding]};
}

NSString* string_to(const std::string& text) {
    auto s = [[NSString alloc] initWithBytes:text.data()
                                      length:text.size()
                                    encoding:NSUTF8StringEncoding];
    if (!s) throw std::runtime_error("Invalid UTF-8");
    return s;
}

NSDictionary* json(NSData* data) {
    if (!data) throw std::runtime_error("Empty JSON response");
    id reply = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![reply isKindOfClass:NSDictionary.class])
        throw std::runtime_error("Invalid JSON response");
    return reply;
}

void wait_for(dispatch_semaphore_t signal, unsigned seconds) {
    if (dispatch_semaphore_wait(signal, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC * seconds)))
        throw std::runtime_error("Local service timed out");
}

void check(NSError* error) {
    if (error) throw std::runtime_error(string_from(error.localizedDescription));
}

void check_status(NSHTTPURLResponse* response) {
    if (response.statusCode != 200)
        throw std::runtime_error("Local service HTTP " + std::to_string(response.statusCode));
}

NSURLSessionConfiguration* config() {
    auto c = NSURLSessionConfiguration.ephemeralSessionConfiguration;
    c.URLCache = nil;
    c.HTTPCookieStorage = nil;
    c.connectionProxyDictionary = @{};
    c.timeoutIntervalForRequest = 30;
    return c;
}

} // namespace

// No redirects. Microphone data and transcripts must stay on loopback.
@interface VoxLocalDelegate : NSObject <NSURLSessionTaskDelegate>
@end

@implementation VoxLocalDelegate
- (void)URLSession:(NSURLSession*)session
                          task:(NSURLSessionTask*)task
    willPerformHTTPRedirection:(NSHTTPURLResponse*)response
                    newRequest:(NSURLRequest*)request
             completionHandler:(void (^)(NSURLRequest*))completion {
    completion(nil);
}
@end

// A serial queue preserves PCM order. The speech worker stays alive until
// didCompleteWithError, even if the sink throws or the session is cancelled.
@interface VoxPCMDelegate : VoxLocalDelegate <NSURLSessionDataDelegate> {
@public
    voxstreamkit::AudioSink sink;
    dispatch_semaphore_t done;
    std::exception_ptr failure;
@private
    unsigned channels, used;
    std::array<unsigned char, 4> frame;
}
@end

@implementation VoxPCMDelegate
- (void)URLSession:(NSURLSession*)session
              dataTask:(NSURLSessionDataTask*)task
    didReceiveResponse:(NSURLResponse*)reply
     completionHandler:(void (^)(NSURLSessionResponseDisposition))completion {
    try {
        auto http = (NSHTTPURLResponse*)reply;
        check_status(http);
        channels = unsigned([http valueForHTTPHeaderField:@"X-Channels"].integerValue);
        if (![[http valueForHTTPHeaderField:@"X-Audio-Encoding"] isEqual:@"pcm_s16le"] ||
            [http valueForHTTPHeaderField:@"X-Sample-Rate"].integerValue != device_rate ||
            (channels != 1 && channels != 2))
            throw std::runtime_error("Expected mono/stereo 48 kHz PCM16 speech");
        completion(NSURLSessionResponseAllow);
    } catch (...) {
        failure = std::current_exception();
        completion(NSURLSessionResponseCancel);
    }
}

- (void)URLSession:(NSURLSession*)session
          dataTask:(NSURLSessionDataTask*)task
    didReceiveData:(NSData*)data {
    if (failure) return;
    try {
        std::array<float, device_frames> buffer;
        std::size_t count = 0;
        for (auto b : std::span<const unsigned char>(static_cast<const unsigned char*>(data.bytes),
                                                     data.length)) {
            frame[used++] = b;
            if (used < 2 * channels) continue;
            auto channel = [&](int i) { return std::int16_t(frame[i] | frame[i + 1] << 8); };
            buffer[count++] = (channel(0) + channel(2 * (channels - 1))) / 65536.f;
            used = 0;
            if (count == buffer.size()) {
                sink(buffer);
                count = 0;
            }
        }
        if (count) sink(std::span(buffer).first(count));
    } catch (...) {
        failure = std::current_exception();
        [task cancel];
    }
}

- (void)URLSession:(NSURLSession*)session
                    task:(NSURLSessionTask*)task
    didCompleteWithError:(NSError*)error {
    if (!failure) {
        try {
            check(error);
            if (used) throw std::runtime_error("Incomplete speech frame");
        } catch (...) {
            failure = std::current_exception();
        }
    }
    dispatch_semaphore_signal(done);
}
@end

namespace voxstreamkit {
namespace {

class AppleService final : public LocalService {
    unsigned port_;
    NSURLSession* api_ = nil;
    NSURLSessionWebSocketTask* ws_ = nil;
    std::mutex speech_mutex_;
    NSURLSession* speech_ = nil;
    bool cancelled_ = false;

    NSMutableURLRequest* post(NSString* path, NSDictionary* params) const {
        auto url =
            [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%u%@", port_, path]];
        auto request = [NSMutableURLRequest requestWithURL:url];
        request.HTTPMethod = @"POST";
        [request setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
        request.HTTPBody = [NSJSONSerialization dataWithJSONObject:params options:0 error:nil];
        if (!request.HTTPBody) throw std::runtime_error("Could not encode JSON request");
        return request;
    }

    void write(NSURLSessionWebSocketMessage* payload) {
        auto signal = dispatch_semaphore_create(0);
        __block NSError* failure = nil;
        [ws_ sendMessage:payload
            completionHandler:^(NSError* error) {
                failure = error;
                dispatch_semaphore_signal(signal);
            }];
        wait_for(signal, 30);
        check(failure);
    }

public:
    explicit AppleService(unsigned port) : port_(port) {
        if (!port || port > 65535) throw std::invalid_argument("Invalid TCP port");
        @autoreleasepool {
            api_ = [NSURLSession sessionWithConfiguration:config()
                                                 delegate:[VoxLocalDelegate new]
                                            delegateQueue:nil];
        }
    }
    ~AppleService() override { cancel(); }

    void open(unsigned silence_ms) override {
        @autoreleasepool {
            if (ws_) throw std::logic_error("Service already open");
            auto url = [NSURL
                URLWithString:[NSString stringWithFormat:@"ws://127.0.0.1:%u/v1/audio/"
                                                         @"stream?silence_ms=%u&silence_db=-48",
                                                         port_, silence_ms]];
            ws_ = [api_ webSocketTaskWithURL:url];
            ws_.maximumMessageSize = 1 << 20;
            [ws_ resume];
        }
    }

    void send(std::span<const std::int16_t> pcm) override {
        static_assert(std::endian::native == std::endian::little);
        @autoreleasepool {
            auto data = [NSData dataWithBytes:pcm.data() length:pcm.size_bytes()];
            write([[NSURLSessionWebSocketMessage alloc] initWithData:data]);
        }
    }

    void finish() override {
        @autoreleasepool {
            write([[NSURLSessionWebSocketMessage alloc] initWithString:@"{\"type\":\"finish\"}"]);
        }
    }

    Recognition receive() override {
        @autoreleasepool {
            auto signal = dispatch_semaphore_create(0);
            __block NSURLSessionWebSocketMessage* reply = nil;
            __block NSError* failure = nil;
            [ws_ receiveMessageWithCompletionHandler:^(NSURLSessionWebSocketMessage* msg,
                                                       NSError* error) {
                reply = msg;
                failure = error;
                dispatch_semaphore_signal(signal);
            }];
            wait_for(signal, 35);
            check(failure);
            NSDictionary* r = json([reply.string dataUsingEncoding:NSUTF8StringEncoding]);
            Recognition rec;
            NSString* type = r[@"type"];
            if ([type isEqual:@"ready"]) {
                if (![r[@"encoding"] isEqual:@"pcm_s16le"] ||
                    [r[@"sample_rate"] intValue] != speech_rate || [r[@"channels"] intValue] != 1)
                    throw std::runtime_error("Expected mono 16 kHz PCM16 input");
                rec.type = Recognition::Type::ready;
            } else if ([type isEqual:@"done"]) {
                rec.type = Recognition::Type::done;
            } else if ([type isEqual:@"partial"] || [type isEqual:@"final"]) {
                rec.type =
                    [type isEqual:@"final"] ? Recognition::Type::final : Recognition::Type::partial;
                rec.text = string_from(r[@"text"]);
                rec.stable = string_from(r[@"stable_text"]);
                rec.end_ms = [r[@"end_ms"] unsignedLongLongValue];
                rec.segment = [r[@"segment"] unsignedIntValue];
                rec.idle = [r[@"idle"] boolValue];
                rec.limit_hit = [r[@"limit_hit"] boolValue];
                rec.handoff = [r[@"handoff"] isKindOfClass:NSDictionary.class];
                if ([r[@"compute_ms"] isKindOfClass:NSNumber.class])
                    rec.compute_ms = [r[@"compute_ms"] doubleValue];
            } else if ([type isEqual:@"error"]) {
                throw std::runtime_error(string_from(r[@"detail"]));
            } else
                throw std::runtime_error("Unexpected ASR response");
            return rec;
        }
    }

    std::string translate(const std::string& text, const std::string& target,
                          const std::optional<Context>& context) override {
        @autoreleasepool {
            NSMutableDictionary* params =
                [@{@"text" : string_to(text), @"target_language" : string_to(target)} mutableCopy];
            if (context)
                params[@"context"] = @{
                    @"text" : string_to(context->source),
                    @"translation" : string_to(context->translation)
                };
            auto signal = dispatch_semaphore_create(0);
            __block NSData* data = nil;
            __block NSHTTPURLResponse* response = nil;
            __block NSError* failure = nil;
            auto task =
                [api_ dataTaskWithRequest:post(@"/v1/text/translations", params)
                        completionHandler:^(NSData* body, NSURLResponse* header, NSError* error) {
                            data = body;
                            response = (NSHTTPURLResponse*)header;
                            failure = error;
                            dispatch_semaphore_signal(signal);
                        }];
            [task resume];
            wait_for(signal, 35);
            check(failure);
            check_status(response);
            return string_from(json(data)[@"text"]);
        }
    }

    void synthesize(const std::string& text, const std::string& language,
                    const AudioSink& consume) override {
        @autoreleasepool {
            auto delegate = [VoxPCMDelegate new];
            delegate->sink = consume;
            delegate->done = dispatch_semaphore_create(0);
            auto request = post(@"/v1/audio/speech", @{
                @"text" : string_to(text),
                @"language" : string_to(language),
                @"playback_id" : NSUUID.UUID.UUIDString
            });
            {
                std::lock_guard lock(speech_mutex_);
                if (cancelled_) throw std::runtime_error("Cancelled");
                speech_ = [NSURLSession sessionWithConfiguration:config()
                                                        delegate:delegate
                                                   delegateQueue:nil];
                [[speech_ dataTaskWithRequest:request] resume];
            }
            dispatch_semaphore_wait(delegate->done, DISPATCH_TIME_FOREVER);
            {
                std::lock_guard lock(speech_mutex_);
                [speech_ finishTasksAndInvalidate];
                speech_ = nil;
            }
            delegate->sink = {};
            if (delegate->failure) std::rethrow_exception(delegate->failure);
        }
    }

    void cancel() noexcept override {
        @autoreleasepool {
            std::lock_guard lock(speech_mutex_);
            if (cancelled_) return;
            cancelled_ = true;
            [ws_ cancel];
            [api_ invalidateAndCancel];
            [speech_ invalidateAndCancel];
        }
    }
};
} // namespace

std::unique_ptr<LocalService> local_service(unsigned port) {
    return std::make_unique<AppleService>(port);
}

bool request_microphone() {
    @autoreleasepool {
        auto status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
        if (status != AVAuthorizationStatusNotDetermined)
            return status == AVAuthorizationStatusAuthorized;
        __block BOOL granted = NO;
        auto signal = dispatch_semaphore_create(0);
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                                 completionHandler:^(BOOL ok) {
                                     granted = ok;
                                     dispatch_semaphore_signal(signal);
                                 }];
        wait_for(signal, 120);
        return granted;
    }
}

} // namespace voxstreamkit
