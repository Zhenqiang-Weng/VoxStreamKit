#include "mlx_model.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace voxstreamkit::asr {
mx::SafetensorsLoad read_weights(const std::filesystem::path& file) {
    auto data = mx::load_safetensors(file.string(), mx::Device::cpu);
    std::vector<array> weights;
    for (const auto& [key, tensor] : data.first) weights.push_back(tensor);
    // Keep slow external storage reads off the Metal command queue.
    mx::eval(std::move(weights));
    return data;
}

namespace {
array positions() {
    std::vector<float> data(13 * 896);
    for (int frame = 0; frame < 13; ++frame)
        for (int j = 0; j < 448; ++j) {
            double angle = frame * std::exp(-std::log(10000.) * j / 447.);
            data[frame * 896 + j] = float(std::sin(angle));
            data[frame * 896 + j + 448] = float(std::cos(angle));
        }
    return mx::astype(array(data.begin(), {13, 896}), mx::float16);
}

array gelu(const array& x) {
    // C++ floating literals can promote an entire encoder and decoder to
    // float32. Match mlx.nn.gelu's weakly typed scalars explicitly.
    static auto run = mx::compile(
        [](const std::vector<array>& inputs) {
            auto& t = inputs[0];
            auto y = t * (array(1.f, t.dtype()) + mx::erf(t / array(std::sqrt(2.f), t.dtype())));
            return std::vector<array>{y * array(.5f, t.dtype())};
        },
        true);
    return run({x})[0];
}

Weights load(const std::filesystem::path& dir) {
    LoadTimes times;
    auto [weights, meta] = read_weights(dir / "streamkit-int8.safetensors");
    if (meta["format"] != "streamkit-mlx-v1" || meta["bits"] != "8" || meta["group_size"] != "64" ||
        meta["mode"] != "affine" || weights.size() != 681)
        throw std::runtime_error("Expected a StreamKit INT8 0.6B checkpoint");
    times.mark("ASR read");
    return weights;
}
} // namespace

Qwen::Qwen(const std::filesystem::path& dir, const std::string& language, bool m4)
    : vocab_(dir, language), w_(load(dir)), position_(positions()) {
    if (m4) m4_.emplace(w_);
}

void Sequence::reset() {
    mel.reset();
    previous.clear();
    conv.reset();
    attention = snapshot = {};
    staged.reset();
    cache.reset();
    history.clear();
    hypotheses.clear();
    boundaries.clear();
    hidden = 0;
    approximate = false;
    audio_end = preview_end = text_start = snapshot_start = replay = prepared = 0;
    stable.clear();
    last.clear();
}

void Qwen::reset() {
    if (single_) single_->reset();
}

array Qwen::linear(const array& x, const std::string& key) const {
    return mx::addmm(w_.at(key + ".bias"), x, mx::transpose(w_.at(key + ".weight")));
}

array Qwen::norm(const array& x, const std::string& key) const {
    return mx::fast::layer_norm(x, w_.at(key + ".weight"), w_.at(key + ".bias"), 1e-5f);
}

void Qwen::cnn(std::span<Round* const> rounds, std::vector<std::vector<float>>& blocks) {
    // Convolution has a fixed 100-frame receptive block. Batch only blocks
    // that changed, retaining exactly matched prefixes on their own lane.
    constexpr int size = 12800;
    struct Patch {
        Sequence& seq;
        int keep, start, count;
    };
    std::vector<Patch> patches;
    std::vector<array> inputs;
    int count = 0;
    for (std::size_t i = 0; i < rounds.size(); ++i) {
        auto& seq = rounds[i]->seq;
        auto& data = blocks[i];
        int total = int(data.size()) / size, keep = 0;
        if (seq.conv) {
            while (keep < total && keep < seq.conv->shape(0)) {
                auto a = data.begin() + keep * size;
                if (!std::equal(a, a + size, seq.previous.begin() + keep * size)) break;
                ++keep;
            }
        }
        if (keep == total) continue;
        inputs.emplace_back(data.begin() + keep * size, mx::Shape{total - keep, 100, 128, 1});
        patches.push_back({seq, keep, count, total - keep});
        seq.previous = std::move(data);
        count += total - keep;
    }
    if (!count) return;
    auto b = inputs.size() == 1 ? inputs[0] : mx::concatenate(inputs, 0);
    auto x = mx::astype(mx::transpose(b, {0, 2, 1, 3}), mx::float16);
    for (int i = 1; i <= 3; ++i) {
        auto name = "audio.conv2d" + std::to_string(i);
        x = mx::conv2d(x, w_.at(name + ".weight"), {2, 2}, {1, 1});
        x = gelu(x + w_.at(name + ".bias"));
    }
    x = mx::reshape(mx::transpose(x, {0, 2, 3, 1}), {count, 13, -1});
    x = mx::matmul(x, mx::transpose(w_.at("audio.conv_out.weight"))) + position_;
    if (m4_) mx::async_eval(x);
    for (auto& [seq, keep, start, n] : patches) {
        auto suffix = n == count ? x : mx::slice(x, {start, 0, 0}, {start + n, 13, 896});
        if (keep)
            suffix = mx::concatenate({mx::slice(*seq.conv, {0, 0, 0}, {keep, 13, 896}), suffix}, 0);
        seq.conv = std::move(suffix);
    }
}

array Qwen::qlinear(const array& x, const std::string& key) const {
    if (m4_ && key != "embed_tokens") return m4_->linear(w_, x, key);
    return mx::quantized_matmul(x, w_.at(key + ".weight"), w_.at(key + ".scales"),
                                w_.at(key + ".biases"), true, 64, 8);
}

array Qwen::embed(const Ids& tokens) const {
    auto ids = array(tokens.begin(), {int(tokens.size())});
    auto rows = [&](const char* name) { return mx::take(w_.at(name), ids, 0); };
    return mx::dequantize(rows("embed_tokens.weight"), rows("embed_tokens.scales"),
                          rows("embed_tokens.biases"), 64, 8);
}

std::vector<array> Qwen::encode(std::span<Round* const> rounds) {
    // Pack real audio rows for all 18 transformer blocks. The convolution
    // cache and bidirectional attention remain separate per conversation.
    struct Part {
        State& state;
        int start, count;
        bool capture;
    };
    std::vector<Part> parts;
    std::vector<std::vector<float>> blocks;
    blocks.reserve(rounds.size());
    std::vector<array> chunks;
    int total = 0;
    for (auto* round : rounds) {
        auto& seq = round->seq;
        auto& attention = seq.attention;
        int frames = seq.mel.update(round->pcm, blocks.emplace_back());
        bool seal = round->pcm.size() == window_size || round->final;
        if (round->confirm || seal || !seq.previews || attention.offset >= frames) {
            attention = {};
            seq.preview_end = 0;
        }
        int count = frames - attention.offset;
        parts.push_back({attention, total, count, seq.previews && round->confirm && !seal});
        total += count;
    }
    cnn(rounds, blocks);
    for (std::size_t i = 0; i < rounds.size(); ++i) {
        auto features = mx::reshape(*rounds[i]->seq.conv, {-1, 896});
        int offset = parts[i].state.offset;
        chunks.push_back(mx::slice(features, {offset, 0}, {offset + parts[i].count, 896}));
    }
    auto x = chunks.size() == 1 ? chunks[0] : mx::concatenate(chunks, 0);
    for (int layer = 0; layer < 18; ++layer) {
        auto p = "audio.layers." + std::to_string(layer) + ".";
        auto h = norm(x, p + "self_attn_layer_norm");
        auto qkv = mx::transpose(mx::reshape(linear(h, p + "self_attn.qkv"), {1, total, 3, 14, 64}),
                                 {2, 0, 3, 1, 4});
        chunks.clear();
        for (auto& [attention, start, n, capture] : parts) {
            auto part =
                n == total ? qkv : mx::slice(qkv, {0, 0, 0, start, 0}, {3, 1, 14, start + n, 64});
            auto triplet = mx::split(part, 3, 0);
            auto keys = mx::squeeze(triplet[1], 0), values = mx::squeeze(triplet[2], 0);
            if (attention.offset) {
                const auto& [k, v] = attention.kv.at(layer);
                keys = mx::concatenate({k, keys}, 2);
                values = mx::concatenate({v, values}, 2);
            } else if (capture) {
                keys = mx::contiguous(keys);
                values = mx::contiguous(values);
                attention.kv.emplace_back(keys, values);
            }
            auto y = mx::fast::scaled_dot_product_attention(mx::squeeze(triplet[0], 0), keys,
                                                            values, .125f);
            chunks.push_back(mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {n, 896}));
        }
        h = chunks.size() == 1 ? chunks[0] : mx::concatenate(chunks, 0);
        x = x + linear(h, p + "self_attn.out_proj");
        h = norm(x, p + "final_layer_norm");
        x = x + linear(gelu(linear(h, p + "fc1")), p + "fc2");
    }
    auto h = norm(x, "audio.ln_post");
    x = linear(gelu(linear(h, "audio.projector.linear_1")), "audio.projector.linear_2");
    mx::async_eval(x);
    chunks.clear();
    for (auto& [attention, start, n, capture] : parts) {
        if (capture) attention.offset = n;
        chunks.push_back(n == total ? x : mx::slice(x, {start, 0}, {start + n, 1024}));
    }
    return chunks;
}

unsigned Qwen::prepare(Sequence& s, int windows) {
    if (windows <= s.prepared || windows > int(s.history.size())) return 0;
    if (!s.staged) s.staged = s.cache.stage();
    std::vector<array> parts;
    if (!s.prepared) parts.push_back(embed(vocab_.head));
    unsigned frames = 0;
    for (int i = int(s.history.size()) - windows + s.prepared; i < int(s.history.size()); ++i) {
        parts.push_back(s.history[i]);
        frames += s.history[i].shape(0);
    }
    try {
        Query q{*s.staged, parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0), 0};
        forward({&q, 1}, true);
        s.prepared = windows;
    } catch (...) {
        s.staged.reset();
        s.prepared = 0;
        throw;
    }
    return frames;
}

std::size_t Qwen::rollover(Sequence& s) {
    if (s.history.size() != 2 || s.boundaries.size() != 3)
        throw std::logic_error("Missing context at rollover");
    const auto target = s.boundaries.front();
    auto cut = s.hidden;
    std::size_t removed = 0, best = SIZE_MAX;
    for (auto i = s.hidden; i <= s.stable.size(); ++i) {
        if (!vocab_.complete(s.stable, i)) continue;
        auto count = lexical_length(vocab_.decode(Ids(s.stable.begin(), s.stable.begin() + i)));
        auto distance = count > target ? count - target : target - count;
        if (distance < best || (distance == best && count <= target)) {
            cut = i;
            removed = count;
            best = distance;
        }
        if (count > target) break;
    }
    s.boundaries.pop_front();
    for (auto& b : s.boundaries) b -= std::min(b, removed);
    s.stable.erase(s.stable.begin(), s.stable.begin() + cut);
    s.last.erase(s.last.begin(), s.last.begin() + cut);
    s.hidden = s.stable.size();
    s.snapshot = {};
    s.hypotheses.clear();
    if (s.staged) {
        s.cache = std::move(*s.staged);
        s.staged.reset();
        s.cache.limit = s.cache.buffer->size;
    } else
        s.cache.reset();
    s.audio_end = s.cache.offset;
    s.preview_end = 0;
    s.replay = 2 - s.prepared;
    s.prepared = 0;
    return cut;
}

void Qwen::rollover() {
    if (!single_) throw std::logic_error("Missing context at rollover");
    rollover(*single_);
}

Transcript Qwen::update(std::span<const std::int16_t> pcm, bool confirm, bool final) {
    if (!single_) single_ = std::make_unique<Sequence>();
    Round round(*single_, pcm, confirm, final);
    Round* one = &round;
    while (!round.result) step({&one, 1});
    return std::move(*round.result);
}
} // namespace voxstreamkit::asr
