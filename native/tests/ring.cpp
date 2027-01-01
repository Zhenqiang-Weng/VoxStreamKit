#include "mlx_model.hpp"

#include <iostream>
#include <stdexcept>

using namespace voxstreamkit::asr;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void append(Ring& r, int n, int value) {
    auto keys = mx::full({1, 8, n, 128}, value, mx::float16);
    auto values = mx::full({1, 8, n, 128}, -value, mx::float16);
    r.ensure(r.offset + n);
    for (int i = 0; i < Ring::layers; ++i) r.append(i, keys, values);
    r.offset += n;
}

void inspect(const Pair& tensors, int n, int expected) {
    auto [k, v] = tensors;
    check(k.shape() == mx::Shape{1, 8, n, 128} && k.shape() == v.shape(), "bad KV shape");
    auto keys = mx::all(mx::equal(k, array(expected, mx::float16)));
    auto values = mx::all(mx::equal(v, array(-expected, mx::float16)));
    mx::eval(keys, values);
    check(keys.item<bool>() && values.item<bool>(), "foreign KV data");
}

void check_range(const Ring& cache, int start, int end, int expected) {
    for (int i : {0, 13, 27}) inspect(cache.read(i, start, end), end - start, expected);
}

void wrap_and_snapshot() {
    Ring current;
    append(current, 300, 1);
    auto next = current.stage();
    check(next.buffer == current.buffer && next.origin == 416 && next.limit == 128,
          "staged allocation");
    append(next, 113, 2);
    append(current, 100, 3);
    check_range(next, 0, 113, 2);
    check_range(current, 0, 300, 1);
    check_range(current, 300, 400, 3);
    // Publish the staged header plus two four-second acoustic windows.
    current = std::move(next);
    current.limit = current.buffer->size;
    append(current, 67, 4);
    check_range(current, 0, 113, 2);
    check_range(current, 113, 180, 4);
    auto old = current.snapshot(120, 26);
    current.offset = 113;
    append(current, 67, 5);
    check_range(current, 113, 180, 5);
    inspect(old.kv.at(27), 26, 4);
    auto* allocation = current.buffer.get();
    current.reset();
    check(!current.offset && !current.origin && current.buffer.get() == allocation, "pool reuse");
    append(current, 12, 6);
    check_range(current, 0, 12, 6);
}

void grow_without_clobber() {
    Ring live;
    append(live, 400, 1);
    auto next = live.stage();
    append(next, 100, 2);
    append(live, 50, 3);
    check(live.buffer != next.buffer, "failed to detach staged prefix");
    check_range(live, 0, 400, 1);
    check_range(live, 400, 450, 3);
    check_range(next, 0, 100, 2);
    next.limit = next.buffer->size;
    append(next, 300, 4);
    append(next, 180, 5);
    check(next.buffer->size >= 580 && next.origin == 0, "wrapped growth lost capacity");
    check_range(next, 0, 100, 2);
    check_range(next, 100, 400, 4);
    check_range(next, 400, 580, 5);
    next.reset();
    check(!next.buffer, "oversize allocation retained");
}

void bounds() {
    Ring cache;
    append(cache, 12, 1);
    bool rejected = false;
    try {
        cache.snapshot(1, 12);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected, "snapshot could read data after the logical end");
    rejected = false;
    try {
        cache.ensure(8193);
    } catch (const std::length_error&) {
        rejected = true;
    }
    check(rejected, "missing growth bound");
}
} // namespace

int main() {
    // No model weights or GPU work are required for the storage checks.
    mx::set_default_device(mx::Device::cpu);
    wrap_and_snapshot();
    grow_without_clobber();
    bounds();
    std::cout << "Native KV ring checks passed\n";
}
