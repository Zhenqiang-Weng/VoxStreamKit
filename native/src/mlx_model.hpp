#pragma once

#include "mlx_tokens.hpp"
#include "mlx_features.hpp"
#include <mlx/mlx.h>

#include <array>
#include <deque>
#include <optional>
#include <span>
#include <unordered_map>

namespace voxstreamkit {
struct MlxCounters;
}
namespace voxstreamkit::asr {
namespace mx = mlx::core;
inline constexpr unsigned window_size = 4 * 16000;
using mx::array;
using Weights = std::unordered_map<std::string, array>;
using Pair = std::pair<array, array>;
mx::SafetensorsLoad read_weights(const std::filesystem::path& file);

struct State {
    std::vector<Pair> kv;
    int offset = 0;
};

// A fixed-size KV allocation per occupied slot. The upcoming prompt may
// occupy a disjoint 128-row tail of the same allocation during idle periods.
struct Ring {
    static constexpr int capacity = 544, reserve = 128, layers = 28;
    struct Storage {
        std::vector<Pair> kv;
        int size;
        explicit Storage(int);
    };
    std::shared_ptr<Storage> buffer;
    int offset = 0, origin = 0, limit = capacity;
    void reset();
    Ring stage();
    void ensure(int end);
    void append(int layer, const array& keys, const array& values);
    Pair read(int layer, int start, int stop) const;
    State snapshot(int start, int count) const;
};

class M4 {
    mx::fast::CustomKernelFunction tile_, vector_, project_, vector_attention_, block_attention_;

public:
    explicit M4(Weights& weights);
    array linear(const Weights& w, const array& x, const std::string& p) const;
    std::vector<array> project(const Weights& w, const array& packed, const array& slots,
                               const std::string& p, const std::vector<Pair>& old) const;
    array attend(const array& q, const Pair& kv, const array& plan) const;
};

struct Transcript {
    std::string text, stable;
    bool limited = false;
};

using Row = std::array<std::pair<int, float>, 5>;
struct Hypothesis {
    Ids ids;
    std::size_t start;
    std::vector<Row> rows;
};

// All writable state is per sequence. The only model owns the tokenizer,
// packed projections, Metal kernels and position table.
struct Sequence {
    MelWindow mel;
    std::optional<array> conv;
    std::vector<float> previous;
    State attention, snapshot;
    Ring cache;
    std::optional<Ring> staged;
    std::deque<array> history;
    std::deque<std::size_t> boundaries;
    std::deque<Hypothesis> hypotheses;
    std::size_t hidden = 0;
    int audio_end = 0, preview_end = 0, text_start = 0, snapshot_start = 0;
    int replay = 0, prepared = 0;
    unsigned fusion = 0;
    bool approximate = false, previews = true;
    Ids stable, last;
    void reset();
};

struct Round {
    Sequence& seq;
    std::span<const std::int16_t> pcm;
    bool confirm, final;
    bool first = true;
    unsigned replayed = 0, retry_tokens = 0, retry_accepted = 0;
    Ids tokens, draft, remaining;
    std::vector<Row> rows;
    std::size_t accepted = 0;
    std::optional<Transcript> result;
    Round(Sequence& s, std::span<const std::int16_t> data, bool commit, bool finish)
        : seq(s), pcm(data), confirm(commit), final(finish) {}
};

struct Query {
    Ring& cache;
    array x;
    int count;
    const State* snapshot = nullptr;
    int front = 0, delta = 0;
};

class Qwen {
    Vocabulary vocab_;
    Weights w_;
    std::optional<M4> m4_;
    array position_;
    State prompt_;
    std::unique_ptr<Sequence> single_;
    std::shared_ptr<MlxCounters> counters_;
    std::vector<array> encode(std::span<Round* const> rounds);
    void cnn(std::span<Round* const> rounds, std::vector<std::vector<float>>& blocks);
    array linear(const array& x, const std::string& key) const;
    array norm(const array& x, const std::string& key) const;
    array qlinear(const array& x, const std::string& key) const;
    array embed(const Ids& tokens) const;
    array forward(std::span<const Query> queries, bool kv_only = false) const;
    Query prefill(Round& round, array features);
    void advance(Round& round, std::span<const int> predictions, std::span<const Row> rows);
    void complete(Round& round, bool limited);
    void fuse(Round& round, std::size_t count);

public:
    Qwen(const std::filesystem::path& directory, const std::string& language, bool m4);
    void counters(std::shared_ptr<MlxCounters> counters) { counters_ = std::move(counters); }
    int step(std::span<Round* const> rounds);
    unsigned next_rows(const Sequence& s, unsigned samples, bool confirm) const;
    void prime(Ring& cache);
    unsigned prepare(Sequence& s, int windows);
    std::size_t rollover(Sequence& s);
    // Single-session CLI uses the same compute code with one lane.
    Transcript update(std::span<const std::int16_t> pcm, bool confirm, bool final);
    void rollover();
    void reset();
};
} // namespace voxstreamkit::asr
