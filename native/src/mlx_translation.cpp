#include "voxstreamkit/mlx.hpp"
#include "mlx_model.hpp"
#include "profile.hpp"
#include "facts.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace voxstreamkit {
namespace {
using namespace asr;

const std::map<std::string, std::pair<std::string, std::string>> languages{
    {"en", {"英语", "English"}}, {"zh", {"中文", "Chinese"}}, {"ja", {"日语", "Japanese"}},
    {"ko", {"韩语", "Korean"}},  {"fr", {"法语", "French"}},  {"es", {"西班牙语", "Spanish"}},
    {"de", {"德语", "German"}}};

Weights load_mt(const std::filesystem::path& dir) {
    LoadTimes times;
    auto [weights, meta] = read_weights(dir / "model.safetensors");
    if (weights.size() != 804 ||
        weights.at("model.embed_tokens.weight").shape() != mx::Shape{120818, 256} ||
        weights.at("model.embed_tokens.scales").shape() != mx::Shape{120818, 32})
        throw std::runtime_error("Expected HY-MT1.5 1.8B affine INT4 weights");
    times.mark("MT read");
    auto fuse = [&](const std::string& out, std::initializer_list<std::string> parts) {
        for (auto field : {".weight", ".scales", ".biases"}) {
            std::vector<array> arrays;
            for (auto& name : parts) {
                arrays.push_back(weights.at(name + field));
                weights.erase(name + field);
            }
            auto joined = mx::concatenate(arrays, 0);
            mx::eval(joined);
            weights.emplace(out + field, joined);
        }
    };
    for (int i = 0; i < 32; ++i) {
        auto p = "model.layers." + std::to_string(i) + ".";
        auto attn = p + "self_attn.";
        fuse(attn + "qkv", {attn + "q_proj", attn + "k_proj", attn + "v_proj"});
        fuse(p + "mlp.gate_up", {p + "mlp.gate_proj", p + "mlp.up_proj"});
    }
    times.mark("MT fuse");
    return weights;
}

array frequencies() {
    float base = float(10000. * std::pow(1000., 128. / 126.));
    return mx::power(array(base), mx::arange(0, 128, 2, mx::float32) / 128.);
}

std::string trim(std::string s) {
    auto begin = s.find_first_not_of(" \r\t\n");
    if (begin == std::string::npos) return {};
    return s.substr(begin, s.find_last_not_of(" \r\t\n") - begin + 1);
}

class HYTranslator final : public Translator {
    std::string source_;
    std::shared_ptr<MlxSchedule> schedule_;
    Bpe tokenizer_;
    Weights w_;
    array freqs_;
    std::atomic<bool> cancelled_{false};
    TranslationStatus status_ = TranslationStatus::normal;

    array linear(const array& input, const std::string& p) const {
        return mx::quantized_matmul(input, w_.at(p + ".weight"), w_.at(p + ".scales"),
                                    w_.at(p + ".biases"), true, 64, 4);
    }

    array norm(const array& input, const std::string& p) const {
        return mx::fast::rms_norm(input, w_.at(p + ".weight"), 1e-5f);
    }

    array embed(const Ids& ids) const {
        auto tokens = array(ids.begin(), {int(ids.size())});
        auto lookup = [&](const char* key) { return mx::take(w_.at(key), tokens, 0); };
        return mx::dequantize(lookup("model.embed_tokens.weight"),
                              lookup("model.embed_tokens.scales"),
                              lookup("model.embed_tokens.biases"), 64, 4);
    }

    void check() const {
        if (cancelled_) throw std::runtime_error("Translation cancelled");
    }

    int step(State& cache, const Ids& tokens, bool prefill = false) const {
        check();
        auto guard = schedule_->acquire(false);
        int n = int(tokens.size());
        auto x = embed(tokens);
        auto heads = [n](const array& t) {
            return mx::transpose(mx::reshape(t, {1, n, -1, 128}), {0, 2, 1, 3});
        };
        // Unlike ASR, apply scaled rotary embeddings *before* QK norm.
        auto rotate = [&](const array& t) {
            return mx::fast::rope(heads(t), 128, false, {}, 1.f, cache.offset, freqs_);
        };
        for (int i = 0; i < 32; ++i) {
            if (prefill && i && i % 8 == 0) {
                mx::eval(x);
                guard.unlock();
                check();
                guard = schedule_->acquire(false);
            }
            auto p = "model.layers." + std::to_string(i) + ".";
            auto a = p + "self_attn.";
            auto h = norm(x, p + "input_layernorm");
            auto qkv = mx::split(linear(h, a + "qkv"), mx::Shape{2048, 2560}, -1);
            auto q = norm(rotate(qkv[0]), a + "query_layernorm");
            auto k = norm(rotate(qkv[1]), a + "key_layernorm");
            auto v = heads(qkv[2]);
            if (cache.offset) {
                auto& [pk, pv] = cache.kv.at(i);
                pk = k = mx::concatenate({pk, k}, 2);
                pv = v = mx::concatenate({pv, v}, 2);
            } else
                cache.kv.emplace_back(k, v);
            h = mx::fast::scaled_dot_product_attention(q, k, v, 1.f / std::sqrt(128.f), -1,
                                                       n > 1 ? "causal" : "");
            x = x + linear(mx::reshape(mx::transpose(h, {0, 2, 1, 3}), {n, 2048}), a + "o_proj");
            h = norm(x, p + "post_attention_layernorm");
            auto gu = mx::split(linear(h, p + "mlp.gate_up"), 2, -1);
            x = x + linear((mx::sigmoid(gu[0]) * gu[0]) * gu[1], p + "mlp.down_proj");
        }
        cache.offset += n;
        if (prefill) {
            mx::eval(x);
            return -1;
        }
        return int(
            mx::argmax(linear(norm(x, "model.norm"), "model.embed_tokens")).item<uint32_t>());
    }

    std::string decode(const std::string& prompt, const std::string& prefix) const {
        Ids tokens{120000, 120006};
        auto source = tokenizer_.encode(prompt);
        tokens.insert(tokens.end(), source.begin(), source.end());
        tokens.push_back(120007);
        if (!prefix.empty()) {
            auto fixed = tokenizer_.encode(prefix);
            tokens.insert(tokens.end(), fixed.begin(), fixed.end());
        }
        int next = tokens.back();
        tokens.pop_back();
        State cache;
        step(cache, tokens, true);
        Ids result;
        for (int i = 0; i < 192; ++i) {
            next = step(cache, {next});
            if (next == 120020 || next == 120001) return trim(tokenizer_.decode(result));
            if (next < 0 || next >= 120000)
                throw std::runtime_error("Unexpected translation token");
            result.push_back(next);
        }
        throw std::runtime_error("Translation exceeded 192 tokens");
    }

public:
    HYTranslator(const std::filesystem::path& path, const std::string& source,
                 std::shared_ptr<MlxSchedule> schedule)
        : source_(source), schedule_(std::move(schedule)), tokenizer_(path), w_(load_mt(path)),
          freqs_(frequencies()) {
        LoadTimes times;
        State warm;
        step(warm, Ids(16, 0), true);
        step(warm, {0});
        times.mark("MT warmup");
    }

    void cancel() noexcept override { cancelled_ = true; }
    TranslationStatus last_status() const noexcept override { return status_; }

    std::string translate(const std::string& text, const std::string& target,
                          const std::optional<Context>& context) override {
        return translate_spoken(text, target, context, 0);
    }
    std::string translate_spoken(const std::string& text, const std::string& target,
                                 const std::optional<Context>& context, unsigned budget) override {
        status_ = TranslationStatus::normal;
        if (!languages.contains(target)) throw std::invalid_argument("Unsupported target");
        if (source_ == target) return text;
        const auto& [zh, en] = languages.at(target);
        bool chinese = source_ == "zh" || source_ == "yue" || target == "zh";
        std::string simple =
            chinese ? "将以下文本翻译为" + zh + "，注意只需要输出翻译后的结果，不要额外解释："
                    : "Translate the following segment into " + en +
                          ", without additional explanation.";
        std::string result;
        std::string length_hint;
        if (budget) {
            bool characters = target == "zh" || target == "ja";
            length_hint = chinese
                              ? "保留关键信息，每行尽量不超过" + std::to_string(budget) +
                                    (characters ? "个字。" : "个词。")
                              : "Preserve key facts. Aim for " + std::to_string(budget) +
                                    (characters ? " characters per line. " : " words per line. ");
        }
        if (context) {
            std::string prompt = chinese ? "将以下文本逐行完整翻译为自然的" + zh +
                                               "，保留原意、细节和编号，只输出译文，不要额外解释："
                                         : "Translate each line in full into natural " + en +
                                               ". Preserve the details. Keep the numbering and "
                                               "output only the translation.";
            result = decode(length_hint + prompt + "\n\n1. " + context->source + "\n2. " + text,
                            "1. " + context->translation + "\n2.");
            if ((text != context->source && context->translation.size() >= 12 &&
                 result.starts_with(context->translation)) ||
                result.find('\n') != std::string::npos || result.starts_with("1. ") ||
                result.starts_with("2. "))
                result.clear();
        }
        if (result.empty()) result = decode(length_hint + simple + "\n\n" + text, {});
        if (result.empty()) throw std::runtime_error("Empty translation");
        if ((source_ == "zh" || source_ == "yue") && target == "en") {
            auto first = facts::verify(text, result);
            if (!first.retry) {
                if (first.translation != result) status_ = TranslationStatus::repaired;
                return first.translation;
            }
            auto retried =
                decode("将以下文本完整翻译为英语，准确保留日期、时间、数字、单位和否定关系，"
                       "只输出译文：\n\n" +
                           text,
                       {});
            auto checked = facts::verify(text, retried);
            if (!checked.retry && !checked.translation.empty()) {
                status_ = TranslationStatus::retried;
                return checked.translation;
            }
            status_ = TranslationStatus::needs_review;
            return first.translation;
        }
        return result;
    }
};

} // namespace

std::unique_ptr<Translator> mlx_translator(const std::filesystem::path& dir,
                                           const std::string& source,
                                           std::shared_ptr<MlxSchedule> schedule) {
    if (!schedule) schedule = std::make_shared<MlxSchedule>();
    return std::make_unique<HYTranslator>(dir, source, std::move(schedule));
}
} // namespace voxstreamkit
