#include "mlx_model.hpp"
#include "kernels.hpp"

#include <stdexcept>
#include <sstream>

namespace voxstreamkit::asr {
namespace {
// Reorder uint8 lanes and FP16 group metadata once at load. This is the
// same 16-column layout as the Python backend's CompactLinear.
void interleave(Weights& w, const std::string& p) {
    auto& weight = w.at(p + ".weight");
    auto& scale = w.at(p + ".scales");
    auto& bias = w.at(p + ".biases");
    int n = scale.shape(0), groups = scale.shape(1);
    if (n % 16 || weight.shape() != mx::Shape{n, groups * 16} || weight.dtype() != mx::uint32 ||
        scale.shape() != bias.shape() || bias.dtype() != mx::float16 ||
        scale.dtype() != mx::float16)
        throw std::invalid_argument("Unexpected INT8 layout " + p);
    auto bytes = mx::reshape(mx::view(weight, mx::uint8), {n / 16, 2, 2, 2, 2, groups, 8, 2, 4});
    auto packed = mx::contiguous(mx::transpose(bytes, {0, 5, 6, 7, 2, 8, 3, 1, 4}));
    weight = mx::view(mx::reshape(packed, {n / 16, groups, 8, 128}), mx::uint32);
    auto transpose = [&](array x) {
        auto z = mx::transpose(mx::reshape(x, {n / 16, 2, 4, 2, groups}), {0, 4, 2, 1, 3});
        return mx::reshape(mx::contiguous(z), {n / 16, groups, 4, 4});
    };
    scale = transpose(scale);
    bias = transpose(bias);
    mx::eval(weight, scale, bias);
}
} // namespace

M4::M4(Weights& weights) {
    auto device = std::get<std::string>(mx::gpu::device_info().at("device_name"));
    if (device != "Apple M4" && !device.starts_with("Apple M4 "))
        throw std::runtime_error("--m4 requires an M4-family GPU");
    std::vector<std::string> args{"x", "w", "scales", "biases"};
    tile_ = mx::fast::metal_kernel("streamkit_m4_int8_prefill", args, {"out"}, metal::tile,
                                   "#include <metal_simdgroup_matrix>\n");
    vector_ = mx::fast::metal_kernel("streamkit_m4_int8_matvec", args, {"out"}, metal::vector);
    project_ = mx::fast::metal_kernel("streamkit_m4_qkv",
                                      {"packed", "qw", "kw", "slots", "old_k", "old_v"},
                                      {"queries", "keys", "values"}, metal::qkv);
    std::vector<std::string> inputs{"q", "keys", "values", "plan"};
    vector_attention_ = mx::fast::metal_kernel("streamkit_m4_ring_vector", inputs, {"out"},
                                               metal::ring_vector, "", false);
    block_attention_ =
        mx::fast::metal_kernel("streamkit_m4_ring_attention", inputs, {"out"}, metal::ring_blocks,
                               "#include <metal_simdgroup_matrix>\n", false);
    for (int i = 0; i < 28; ++i) {
        auto p = "layers." + std::to_string(i) + ".";
        for (auto name : {"self_attn.qkv", "self_attn.o_proj", "mlp.gate_up", "mlp.down_proj"})
            interleave(weights, p + name);
    }
}

array M4::linear(const Weights& w, const array& x, const std::string& p) const {
    const auto& weight = w.at(p + ".weight");
    int n = weight.shape(0) * 16, k = weight.shape(1) * 64, m = x.shape(0);
    if (x.dtype() != mx::float16 || x.shape() != mx::Shape{m, k} || m < 1) {
        std::ostringstream why;
        why << "Invalid M4 projection input for " << p << ' ' << x.dtype() << ' ' << m << " x "
            << x.shape(-1) << ", expected FP16 " << m << " x " << k;
        throw std::logic_error(why.str());
    }
    std::vector<array> inputs{mx::reshape(x, {1, m, k}), weight, w.at(p + ".scales"),
                              w.at(p + ".biases")};
    int sg = k == 1024 ? 4 : 16;
    // Two neighboring output tiles reuse one activation fragment. Short
    // odd groups of eight avoid rounding e.g. 33 rows all the way to 48.
    int tm = m > 16 && m <= 56 && (m - 1) % 16 < 8 ? 1 : 2;
    int tn = m <= 16 || n % 32 ? 1 : 2;
    auto result =
        m <= 4 ? vector_(inputs, {{m, n}}, {mx::float16}, {32 * sg * (n / 16), 1, 1},
                         {32 * sg, 1, 1}, {{"M", m}, {"K", k}, {"N", n}, {"SG", sg}}, {}, false, {})
               : tile_(inputs, {{m, n}}, {mx::float16},
                       {n / (16 * tn) * 32, (m + 8 * tm - 1) / (8 * tm), 1}, {32, 1, 1},
                       {{"K", k}, {"N", n}, {"TM", tm}, {"TN", tn}}, {}, false, {});
    return result.front();
}

std::vector<array> M4::project(const Weights& w, const array& packed, const array& slots,
                               const std::string& p, const std::vector<Pair>& old) const {
    auto& q = w.at(p + "q_norm.weight");
    auto& k = w.at(p + "k_norm.weight");
    int n = packed.shape(0);
    if (packed.shape(1) != 4096 || q.size() != 128 || k.size() != 128)
        throw std::logic_error("Unexpected QKV head dimensions");
    int m = slots.shape(0);
    std::vector<array> keys, values;
    for (auto& [key, value] : old) {
        keys.push_back(key);
        values.push_back(value);
    }
    auto join = [](const auto& spans, const auto& empty) {
        if (spans.empty()) return empty;
        return spans.size() == 1 ? spans[0] : mx::concatenate(spans, 2);
    };
    return project_(
        {mx::reshape(packed, {1, n, 4096}), q, k, slots, join(keys, q), join(values, k)},
        {{1, 16, n, 128}, {1, 8, m, 128}, {1, 8, m, 128}}, {mx::float16, mx::float16, mx::float16},
        {1024, m, 1}, {128, 1, 1}, {}, {}, false, {});
}

array M4::attend(const array& q, const Pair& kv, const array& plan) const {
    int n = q.shape(2);
    std::vector<array> args{q, kv.first, kv.second, plan};
    if (n <= 4)
        return vector_attention_(args, {q.shape()}, {mx::float16}, {1024 * 16, n, 1}, {1024, 1, 1},
                                 {}, {}, false, {})[0];
    return block_attention_(args, {q.shape()}, {mx::float16}, {32 * 16, (n + 7) / 8, 1}, {32, 1, 1},
                            {}, {}, false, {})[0];
}
} // namespace voxstreamkit::asr
