#include "mlx_model.hpp"

#include <stdexcept>

namespace voxstreamkit::asr {
namespace {
array rows(const array& a, int start, int count) {
    return mx::slice(a, {0, 0, start, 0}, {1, 8, start + count, 128});
}
void put(array& dst, const array& src, int start) {
    dst = mx::slice_update(dst, src, {0, 0, start, 0}, {1, 8, start + src.shape(2), 128});
}
} // namespace

Ring::Storage::Storage(int n) : size(n) {
    if (n % 8 || n < capacity) throw std::logic_error("Unaligned KV allocation");
    kv.reserve(layers);
    for (int i = 0; i < layers; ++i)
        kv.emplace_back(mx::zeros({1, 8, n, 128}, mx::float16),
                        mx::zeros({1, 8, n, 128}, mx::float16));
}

void Ring::reset() {
    // Retain the physical allocation, never its logical contents. Do not
    // permanently hold an unusually large slab after an outlier utterance.
    if (buffer && buffer->size != capacity) buffer.reset();
    offset = origin = 0;
    limit = capacity;
}

Ring Ring::stage() {
    Ring next;
    if (buffer && buffer->size == capacity && offset <= capacity - reserve) {
        limit = capacity - reserve;
        next.buffer = buffer;
        next.origin = (origin + limit) % capacity;
        next.limit = reserve;
    }
    return next;
}

void Ring::ensure(int end) {
    if (end < offset || end > 8192) throw std::length_error("ASR context exhausted");
    if (!buffer) buffer = std::make_shared<Storage>(capacity);
    if (end <= limit) return;
    // Detach before overwriting any part of another live logical prefix.
    auto n = std::max(capacity, (end + 127) / 128 * 128);
    auto replacement = std::make_shared<Storage>(n);
    if (offset) {
        for (int i = 0; i < layers; ++i) {
            auto [keys, values] = read(i, 0, offset);
            put(replacement->kv[i].first, keys, 0);
            put(replacement->kv[i].second, values, 0);
        }
    }
    buffer = std::move(replacement);
    origin = 0;
    limit = n;
}

void Ring::append(int layer, const array& keys, const array& values) {
    auto& [k, v] = buffer->kv.at(layer);
    int pos = (origin + offset) % buffer->size;
    int count = keys.shape(2), first = buffer->size - pos;
    if (offset + count > limit) throw std::logic_error("KV write outside reserved span");
    if (count <= first) {
        put(k, keys, pos);
        put(v, values, pos);
    } else {
        put(k, rows(keys, 0, first), pos);
        put(v, rows(values, 0, first), pos);
        put(k, rows(keys, first, count - first), 0);
        put(v, rows(values, first, count - first), 0);
    }
}

Pair Ring::read(int layer, int start, int stop) const {
    if (start < 0 || start >= stop || stop > limit) throw std::logic_error("Invalid KV span");
    int pos = (origin + start) % buffer->size;
    int count = stop - start, first = buffer->size - pos;
    auto get = [&](const array& a) {
        if (count <= first) return rows(a, pos, count);
        return mx::concatenate({rows(a, pos, first), rows(a, 0, count - first)}, 2);
    };
    const auto& [k, v] = buffer->kv.at(layer);
    return {get(k), get(v)};
}

State Ring::snapshot(int start, int count) const {
    if (start + count > offset) throw std::logic_error("Snapshot exceeds KV prefix");
    State out;
    out.offset = count;
    out.kv.reserve(layers);
    for (int i = 0; i < layers; ++i) {
        auto [k, v] = read(i, start, start + count);
        out.kv.emplace_back(mx::contiguous(k), mx::contiguous(v));
    }
    return out;
}
} // namespace voxstreamkit::asr
