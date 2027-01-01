#include "voxstreamkit/moss.hpp"
#include "moss_prompt.hpp"
#include "profile.hpp"

#include <onnxruntime_cxx_api.h>
#include <sentencepiece_processor.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace voxstreamkit::moss {
namespace {
using Path = std::filesystem::path;
using Tensors = std::vector<Ort::Value>;
using Feed = std::vector<const OrtValue*>;
using Shape = std::vector<std::int64_t>;

// Match the two fixed PCG64 streams in the reference sampler. Each step
// consumes one assistant draw followed by all 16 codebook draws.
class Draws {
    using U128 = __uint128_t;
    static constexpr U128 word(uint64_t high, uint64_t low) { return (U128(high) << 64) | low; }
    U128 state_, increment_;

public:
    explicit Draws(bool short_question) {
        state_ = short_question ? word(0xe8aae0c2828f2ad6ULL, 0x18472d641e150a5aULL)
                                : word(0x160ad84006fe21eaULL, 0xf69b873d9fe45409ULL);
        increment_ = short_question ? word(0x652f848efd5fe736ULL, 0x062c9ce83bd987f9ULL)
                                    : word(0x50c8fb163c7cea4eULL, 0xd0f51ce6006e4325ULL);
    }
    float next() {
        state_ = state_ * word(0x2360ed051fc65da4ULL, 0x4385df649fccf645ULL) + increment_;
        auto v = std::rotr(uint64_t((state_ >> 64) ^ state_), int(state_ >> 122));
        return float(std::min(double(v >> 11) * 0x1.0p-53, .99999994));
    }
};

struct Graph {
    Ort::Session session;
    std::vector<std::string> inputs, outputs;
    std::vector<const char*> args, results;

    static Ort::SessionOptions options(unsigned threads) {
        if (threads < 1 || threads > 16) throw std::invalid_argument("Invalid TTS threads");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(int(threads));
        opts.SetInterOpNumThreads(1);
        opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
        return opts;
    }

    Graph(Ort::Env& env, const Path& path, unsigned threads, int in, int out)
        : session(env, path.c_str(), options(threads)) {
        if (session.GetInputCount() != std::size_t(in) ||
            session.GetOutputCount() != std::size_t(out))
            throw std::runtime_error("Unexpected ONNX signature " + path.string());
        Ort::AllocatorWithDefaultOptions alloc;
        for (int i = 0; i < in; ++i)
            inputs.emplace_back(session.GetInputNameAllocated(i, alloc).get());
        for (int i = 0; i < out; ++i)
            outputs.emplace_back(session.GetOutputNameAllocated(i, alloc).get());
        for (auto& name : inputs) args.push_back(name.c_str());
        for (auto& name : outputs) results.push_back(name.c_str());
    }

    Tensors run(const Feed& feed) {
        if (feed.size() != args.size()) throw std::logic_error("Incomplete ONNX feed");
        std::vector<OrtValue*> out(results.size(), nullptr);
        auto status = Ort::GetApi().Run(session, nullptr, args.data(), feed.data(), feed.size(),
                                        results.data(), results.size(), out.data());
        Tensors owned;
        owned.reserve(out.size());
        for (auto* item : out) owned.emplace_back(item);
        Ort::ThrowOnError(status);
        return owned;
    }
};

template <class T> Ort::Value tensor(T* ptr, std::size_t n, const Shape& shape) {
    static auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<T>(memory, ptr, n, shape.data(), shape.size());
}

template <class T>
Ort::Value zeros(Ort::AllocatorWithDefaultOptions& a, const Shape& shape, T value = {}) {
    auto v = Ort::Value::CreateTensor<T>(a, shape.data(), shape.size());
    auto n = v.GetTensorTypeAndShapeInfo().GetElementCount();
    if (n) std::fill_n(v.template GetTensorMutableData<T>(), n, value);
    return v;
}

void append(Feed& feed, const Tensors& values, std::size_t skip = 0) {
    for (auto it = values.begin() + skip; it != values.end(); ++it) feed.push_back(*it);
}

std::vector<std::size_t> boundaries(const std::string& text) {
    std::vector<std::size_t> result;
    for (std::size_t i = 0; i < text.size(); ++i)
        if ((text[i] & 0xc0) != 0x80) result.push_back(i);
    result.push_back(text.size());
    return result;
}

struct Endpoint {
    unsigned voiced = 0, quiet = 0, minimum = 0, release = 0;
    float bias = 0;

    Endpoint(const std::string& text, const std::string& language) {
        bool ja = language == "ja";
        if (language != "zh" && !ja) return;
        auto indices = boundaries(text);
        if (indices.size() < 3 || indices.size() > (ja ? 18u : 10u)) return;
        auto end = text.substr(indices[indices.size() - 2]);
        if (std::string("。.!！?？").find(end) == std::string::npos) return;
        std::size_t n = indices.size() - 2;
        for (std::size_t i = 0; i < n; ++i) {
            auto ch = text.substr(indices[i], indices[i + 1] - indices[i]);
            if ((ch >= "一" && ch <= "鿿") || (ja && ((ch >= "ぁ" && ch <= "ヿ") || ch == "々")))
                continue;
            return;
        }
        minimum =
            std::lround(device_rate * (ja ? std::max(.48, n * .075) : std::max(.32, n * .10)));
        release = ja ? 3840 : 7680;
        bias = ja ? .95f : .999f;
    }
    void observe(std::span<const float> left, std::span<const float> right) {
        if (!minimum || left.empty()) return;
        double power = 0;
        float peak = 0;
        for (auto channel : {left, right})
            for (auto v : channel) {
                power += v * v;
                peak = std::max(peak, std::abs(v));
            }
        if (peak > .015f) voiced += left.size();
        quiet = peak < .005f && power < 2 * left.size() * 1e-6 ? quiet + left.size() : 0;
    }
    float choose(float v) const {
        return minimum && voiced >= minimum && quiet >= release ? std::max(bias, v) : v;
    }
};
} // namespace

class Nano final : public Synthesizer {
    Ort::Env env_{ORT_LOGGING_LEVEL_ERROR, "VoxStreamKit"};
    Ort::AllocatorWithDefaultOptions alloc_;
    Manifest manifest_;
    sentencepiece::SentencePieceProcessor tokenizer_;
    std::vector<float> table_;
    Graph global_, local_, codec_;
    Tensors global_table_, local_table_, empty_, initial_, prefix_;
    std::string cached_voice_;
    std::atomic<bool> stop_{false};

    static Path tts(const Path& root) { return root / "MOSS-TTS-Nano-100M-ONNX"; }
    static Path codec(const Path& root) { return root / "MOSS-Audio-Tokenizer-Nano-ONNX"; }

    Ort::Value embedding(std::string key) {
        if (key.starts_with("core.")) key.erase(0, 5);
        if (key == "model.transformer.wte.weight")
            return tensor(table_.data(), 16384 * 768, {16384, 768});
        for (int i = 0; i < 16; ++i) {
            if (key == "model.audio_embeddings." + std::to_string(i) + ".weight")
                return tensor(table_.data() + (16384 + i * 1024) * 768, 1024 * 768, {1024, 768});
        }
        throw std::runtime_error("Unexpected embedding " + key);
    }

    void initialize() {
        for (unsigned i = 27; i < global_.inputs.size(); ++i)
            global_table_.push_back(embedding(global_.inputs[i]));
        for (unsigned i = 4; i < local_.inputs.size(); ++i)
            local_table_.push_back(embedding(local_.inputs[i]));
        for (int i = 0; i < 24; ++i) {
            auto name = std::string(i % 2 ? "value_" : "key_") + std::to_string(i / 2);
            if (global_.inputs[i + 1] != "past_" + name ||
                global_.outputs[i + 1] != "present_" + name)
                throw std::runtime_error("Unexpected MOSS KV order");
            empty_.push_back(zeros<float>(alloc_, {1, 0, 12, 64}));
        }
        for (std::size_t i = 2; i < codec_.inputs.size(); ++i) {
            auto info = codec_.session.GetInputTypeInfo(i);
            auto spec = info.GetTensorTypeAndShapeInfo();
            auto shape = spec.GetShape();
            auto key = codec_.inputs[i];
            auto split = key.find_last_of('_');
            if (split == std::string::npos || codec_.outputs[i] != key.insert(split, "_out"))
                throw std::runtime_error("Unexpected MOSS decoder order");
            if (spec.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                initial_.push_back(zeros<float>(alloc_, shape));
            else if (spec.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)
                initial_.push_back(zeros<int32_t>(
                    alloc_, shape, key.find("positions") == std::string::npos ? 0 : -1));
            else
                throw std::runtime_error("Unexpected MOSS cache data type");
        }
    }

    Tensors forward(std::span<int32_t> ids, const Tensors& cache) {
        if (cache.size() != 24 && cache.size() != 25) throw std::logic_error("Invalid Nano KV");
        int64_t offset = cache.back().GetTensorTypeAndShapeInfo().GetShape().at(1);
        int64_t n = ids.size() / 17;
        auto input = tensor(ids.data(), ids.size(), {1, n, 17});
        auto pos = zeros<int64_t>(alloc_, {1, n});
        std::iota(pos.GetTensorMutableData<int64_t>(), pos.GetTensorMutableData<int64_t>() + n,
                  offset);
        auto mask = zeros<bool>(alloc_, {1, 1, n, offset + n});
        auto* blocked = mask.GetTensorMutableData<bool>();
        for (int64_t i = 0; i < n; ++i)
            std::fill(blocked + i * (offset + n) + offset + i + 1, blocked + (i + 1) * (offset + n),
                      true);
        Feed feed{input};
        append(feed, cache, cache.size() - 24);
        feed.push_back(pos);
        feed.push_back(mask);
        append(feed, global_table_);
        return global_.run(feed);
    }

    Tensors prefill(const Tokens& ids, const std::string& voice) {
        auto rows = manifest_.prompt(ids, voice);
        const auto start = rows.size() / 17 - ids.size() - manifest_.assistant.size() - 1;
        const auto reusable = (start / 16) * 16 * 17;
        if (!reusable) return forward(rows, empty_);
        if (voice != cached_voice_) {
            // Keep only immutable reference rows, never text or generated audio.
            auto state = forward(std::span(rows).first(reusable), empty_);
            state.erase(state.begin());
            prefix_ = std::move(state);
            cached_voice_ = voice;
        }
        return forward(std::span(rows).subspan(reusable), prefix_);
    }

    void generate(const Tokens& ids, const std::string& voice, Draws& random, Endpoint endpoint,
                  const AudioSink& sink) {
        check();
        auto decoder = prefill(ids, voice);
        Tensors state;
        auto seen = zeros<int32_t>(alloc_, {1, 16, 1024});
        std::array<int32_t, 17> step{9};
        std::array<float, 17> draws{};
        auto assistant = tensor(draws.data(), 1, {1});
        auto audio = tensor(draws.data() + 1, 16, {1, 16});
        auto codes = tensor(step.data() + 1, 16, {1, 1, 16});
        auto one = zeros<int32_t>(alloc_, {1}, 1);
        for (int i = 0; i < manifest_.limit; ++i) {
            check();
            for (auto& draw : draws) draw = random.next();
            draws[0] = endpoint.choose(draws[0]);
            auto size = decoder[0].GetTensorTypeAndShapeInfo().GetElementCount();
            if (size < 768) throw std::runtime_error("Short MOSS hidden state");
            auto hidden =
                tensor(decoder[0].GetTensorMutableData<float>() + size - 768, 768, {1, 768});
            Feed sample{hidden, seen, assistant, audio};
            append(sample, local_table_);
            auto frame = local_.run(sample);
            if (!frame[0].GetTensorData<int32_t>()[0]) return;
            if (frame[1].GetTensorTypeAndShapeInfo().GetElementCount() != 16)
                throw std::runtime_error("Unexpected audio code width");
            for (int j = 0; j < 16; ++j) {
                int id = frame[1].GetTensorData<int32_t>()[j];
                if (id < 0 || id >= 1024) throw std::runtime_error("Audio code out of range");
                seen.GetTensorMutableData<int32_t>()[j * 1024 + id] = 1;
                step[1 + j] = id;
            }
            Feed decode{codes, one};
            if (state.empty())
                append(decode, initial_);
            else
                append(decode, state, 2);
            state = codec_.run(decode);
            int n = *state[1].GetTensorData<int32_t>();
            auto shape = state[0].GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 3 || shape[0] != 1 || shape[1] != 2 || n < 0 || n > shape[2])
                throw std::runtime_error("Invalid stereo output");
            if (n) {
                auto* source = state[0].GetTensorData<float>();
                endpoint.observe({source, std::size_t(n)}, {source + shape[2], std::size_t(n)});
                std::array<float, device_frames> out{};
                auto sample16 = [](float f) {
                    if (!std::isfinite(f)) throw std::runtime_error("Invalid audio sample");
                    return int(std::clamp(f * 32768, -32768.f, 32767.f));
                };
                for (int j = 0; j < n;) {
                    int count = std::min(n - j, int(out.size()));
                    for (int k = 0; k < count; ++k)
                        out[k] = (sample16(source[j + k]) + sample16(source[j + k + shape[2]])) /
                                 65536.f;
                    sink(std::span(out).first(count));
                    j += count;
                }
            }
            decoder = forward(step, decoder);
        }
        throw std::runtime_error("MOSS reached its frame limit");
    }

    Tokens encode(const std::string& text) const {
        Tokens tokens;
        auto status = tokenizer_.Encode(text, &tokens);
        if (!status.ok() || tokens.empty()) throw std::runtime_error("Could not tokenize speech");
        return tokens;
    }

    void check() const {
        if (stop_) throw std::runtime_error("Speech cancelled");
    }

public:
    Nano(const Path& root, unsigned threads)
        : manifest_(tts(root) / "browser_poc_manifest.json"), table_(32768 * 768),
          global_(env_, tts(root) / "voxstreamkit_global.onnx", threads, 44, 25),
          local_(env_, tts(root) / "voxstreamkit_local.onnx", threads, 20, 2),
          codec_(env_, codec(root) / "moss_audio_tokenizer_decode_step.onnx", threads, 54, 54) {
        env_.DisableTelemetryEvents();
        auto status = tokenizer_.Load((tts(root) / "tokenizer.model").string());
        if (!status.ok() || tokenizer_.GetPieceSize() != 16384)
            throw std::runtime_error("Invalid MOSS tokenizer");
        std::ifstream data(tts(root) / "voxstreamkit_embeddings.f32", std::ios::binary);
        data.read(reinterpret_cast<char*>(table_.data()), table_.size() * sizeof(float));
        if (!data || data.peek() != EOF) throw std::runtime_error("Invalid MOSS embedding table");
        initialize();
    }

    void cancel() noexcept override { stop_ = true; }

    static std::string preset(const std::string& language) {
        return language == "ja" ? "Mei" : language == "zh" ? "Junhao" : "Ava";
    }

    void prepare(const std::string& language) override {
        if (!cached_voice_.empty() && cached_voice_ == preset(language)) return;
        LoadTimes times;
        prefill({}, preset(language));
        times.mark("TTS voice prefix");
    }

    void synthesize(const std::string& text, const std::string& language,
                    const AudioSink& sink) override {
        synthesize_voice(text, language, {}, sink);
    }

    std::vector<std::string> voices() const override {
        std::vector<std::string> names;
        for (const auto& [name, codes] : manifest_.voices) names.push_back(name);
        return names;
    }

    void synthesize_voice(const std::string& text, const std::string& language,
                          const std::string& requested, const AudioSink& sink) override {
        if (text.empty() || !sink) throw std::invalid_argument("Missing speech or sink");
        auto voice = requested.empty() ? preset(language) : requested;
        Draws random(language == "ja" && boundaries(text).size() <= 9 &&
                     (text.ends_with("?") || text.ends_with("？")));
        Endpoint endpoint(text, language);
        auto remaining = text;
        while (!remaining.empty()) {
            auto ids = encode(remaining);
            if (ids.size() <= 48) {
                generate(ids, voice, random, endpoint, sink);
                return;
            }
            auto offsets = boundaries(remaining);
            std::size_t lo = 1, hi = offsets.size() - 1;
            while (hi > lo + 1) {
                auto mid = (lo + hi) / 2;
                if (encode(remaining.substr(0, offsets[mid])).size() <= 48)
                    lo = mid;
                else
                    hi = mid;
            }
            std::size_t end = 0;
            for (auto marks : {std::string_view("。！？.!?；;\n"), std::string_view("，,、 ")}) {
                for (auto i = lo; i > lo / 2; --i) {
                    auto ch = remaining.substr(offsets[i - 1], offsets[i] - offsets[i - 1]);
                    if (marks.find(ch) != std::string_view::npos) {
                        end = i;
                        break;
                    }
                }
                if (end) break;
            }
            auto split = offsets[end ? end : lo];
            auto segment = remaining.substr(0, split);
            segment.erase(segment.find_last_not_of(" \r\n\t") + 1);
            if (!segment.empty()) generate(encode(segment), voice, random, endpoint, sink);
            remaining.erase(0, split);
            remaining.erase(0, remaining.find_first_not_of(" \r\n\t"));
        }
    }
};
} // namespace voxstreamkit::moss

namespace voxstreamkit {
std::unique_ptr<Synthesizer> moss_synthesizer(const std::filesystem::path& root, unsigned threads) {
    return std::make_unique<moss::Nano>(root, threads);
}
} // namespace voxstreamkit
