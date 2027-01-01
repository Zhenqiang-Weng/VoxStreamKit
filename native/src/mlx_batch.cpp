#include "mlx_model.hpp"
#include "voxstreamkit/mlx.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace voxstreamkit::asr {
namespace {
array pack(const std::vector<array>& arrays, int axis = 0) {
    return arrays.size() == 1 ? arrays[0] : mx::concatenate(arrays, axis);
}
array rows(const array& a, int start, int n) {
    return a.shape(0) == n ? a : mx::slice(a, {start, 0}, {start + n, a.shape(1)});
}
array heads(const array& a, int start, int n) {
    return a.shape(2) == n ? a : mx::slice(a, {0, 0, start, 0}, {1, a.shape(1), start + n, 128});
}
array swiglu(const std::vector<array>& gu) {
    // Match mlx_lm's shapeless fused SwiGLU across prefill and vector shapes.
    static auto run = mx::compile(
        [](const std::vector<array>& a) {
            return std::vector<array>{(a[0] * mx::sigmoid(a[0])) * a[1]};
        },
        true);
    return run(gu)[0];
}
array plan(int origin, int end, int front, int gap) {
    std::array<unsigned, 4> data{unsigned(origin), unsigned(end), unsigned(front), unsigned(gap)};
    return array(data.begin(), {4});
}
struct Route {
    int row, key, n, count, end;
    std::optional<array> mask, suffix;
};
} // namespace

array Qwen::forward(std::span<const Query> queries, bool kv_only) const {
    // Linear layers see a single, unpadded tensor. KV positions are local
    // even if another request inserts a cached preview into the same batch.
    std::vector<Route> routes;
    std::vector<array> parts;
    Ids layout;
    int total = 0, old = 0, predictions = 0;
    for (auto& query : queries) {
        auto& cache = query.cache;
        int n = query.x.shape(0), start = cache.offset;
        int gap = query.snapshot ? query.snapshot->offset : 0;
        int count = n + gap;
        if (n <= 0 || (!kv_only && (query.count <= 0 || query.count > n)) ||
            (gap && (!m4_ || query.front <= 0 || query.front >= n)))
            throw std::logic_error("Invalid packed attention layout");
        if (counters_ && m4_ && start + count > cache.limit) ++counters_->grows;
        cache.ensure(start + count);
        Route r{total, total + old, n, count, start + count, {}, {}};
        if (m4_) {
            bool wrapped = cache.origin + r.end > cache.buffer->size;
            if (counters_ && (wrapped || gap)) ++counters_->tiled_attention;
            if (counters_ && wrapped) ++counters_->wrapped;
            if (wrapped || gap) r.mask = plan(cache.origin, r.end, query.front, gap);
            if (wrapped) r.suffix = plan(cache.origin, r.end, 0, 0);
            for (int i = 0; i < n; ++i) {
                if (i == query.front && gap)
                    for (int t = 0; t < gap; ++t) {
                        layout.push_back(~old++);
                        layout.push_back(query.delta);
                    }
                layout.push_back(total + i);
                layout.push_back(start + i + (i >= query.front ? gap : 0));
            }
        }
        routes.push_back(std::move(r));
        parts.push_back(query.x);
        total += n;
        predictions += query.count;
    }
    std::optional<array> slots;
    if (m4_) {
        slots.emplace(layout.begin(), mx::Shape{total + old, 2});
        if (counters_) ++(total <= 4 ? counters_->vectors : counters_->tiles);
    }
    auto rms = [&](const array& input, const std::string& key) {
        return mx::fast::rms_norm(input, w_.at(key + ".weight"), 1e-6f);
    };
    auto x = pack(parts);
    std::vector<array> residual;
    std::vector<Pair> history;
    for (int layer = 0; layer < Ring::layers; ++layer) {
        auto p = "layers." + std::to_string(layer) + ".";
        auto h = rms(x, p + "input_layernorm");
        auto packed = qlinear(h, p + "self_attn.qkv");
        history.clear();
        if (old)
            for (auto& query : queries)
                if (query.snapshot) history.push_back(query.snapshot->kv.at(layer));
        auto qkv = m4_ ? m4_->project(w_, packed, *slots, p + "self_attn.", history)
                       : mx::split(packed, mx::Shape{2048, 3072}, -1);
        const bool last = layer + 1 == Ring::layers;
        const bool trim = last && !kv_only && predictions != total;
        parts.clear();
        for (std::size_t i = 0; i < routes.size(); ++i) {
            const auto& query = queries[i];
            auto& cache = query.cache;
            const auto& r = routes[i];
            auto select = [&](int index) {
                if (m4_)
                    return index ? heads(qkv[index], r.key, r.count) : heads(qkv[0], r.row, r.n);
                auto a = mx::transpose(mx::reshape(rows(qkv[index], r.row, r.n), {1, r.n, -1, 128}),
                                       {0, 2, 1, 3});
                if (index == 2) return a;
                return mx::fast::rope(rms(a, p + (index ? "self_attn.k_norm" : "self_attn.q_norm")),
                                      128, false, 1e6f, 1.f, cache.offset);
            };
            cache.append(layer, select(1), select(2));
            if (last && kv_only) continue;
            auto q = select(0);
            if (trim) {
                q = heads(q, r.n - query.count, query.count);
                residual.push_back(rows(x, r.row + r.n - query.count, query.count));
            }
            const auto& mask = trim ? r.suffix : r.mask;
            if (mask) {
                parts.push_back(m4_->attend(q, cache.buffer->kv[layer], *mask));
            } else {
                auto [k, v] = cache.read(layer, 0, r.end);
                parts.push_back(mx::fast::scaled_dot_product_attention(
                    q, k, v, 1.f / std::sqrt(128.f), -1, q.shape(2) > 1 ? "causal" : ""));
            }
        }
        if (last && kv_only) break;
        if (trim) x = pack(residual);
        h = mx::reshape(mx::transpose(pack(parts, 2), {0, 2, 1, 3}), {x.shape(0), 2048});
        x = x + qlinear(h, p + "self_attn.o_proj");
        h = rms(x, p + "post_attention_layernorm");
        auto gu = mx::split(qlinear(h, p + "mlp.gate_up"), 2, -1);
        x = x + qlinear(swiglu(gu), p + "mlp.down_proj");
        // Queue the built portion while the CPU records later layers.
        // No host-side readback or interleaving of one lane's KV writes.
        if (m4_ ? (layer == 5 || layer == 15) : (layer == 5 && total <= 4 && !kv_only))
            mx::async_eval(x);
    }
    for (std::size_t i = 0; i < queries.size(); ++i) queries[i].cache.offset = routes[i].end;
    if (kv_only) {
        parts.clear();
        for (auto& query : queries)
            for (auto& [k, v] : query.cache.buffer->kv) {
                parts.push_back(k);
                parts.push_back(v);
            }
        mx::eval(std::move(parts));
        return x;
    }
    return qlinear(rms(x, "norm"), "embed_tokens");
}

void Qwen::prime(Ring& cache) {
    // Only the causal system/user header is invariant across recordings.
    // Seal a compact snapshot rather than keeping a reference to the slab.
    cache.reset();
    Query header{cache, embed(vocab_.head), 0};
    forward({&header, 1}, true);
    prompt_ = cache.snapshot(0, cache.offset);
    std::vector<array> values;
    for (auto& [k, v] : prompt_.kv) {
        values.push_back(k);
        values.push_back(v);
    }
    mx::eval(std::move(values));
    cache.reset();
    if (m4_) {
        // Prime the 8x32 variant even with a single slot. The header above
        // and the wrapped pass below cover 16x16 and 16x32 respectively.
        values.clear();
        for (auto name : {"self_attn.qkv", "self_attn.o_proj", "mlp.gate_up", "mlp.down_proj"}) {
            auto key = std::string("layers.0.") + name;
            int width = w_.at(key + ".weight").shape(1) * 64;
            values.push_back(qlinear(mx::zeros({24, width}, mx::float16), key));
        }
        mx::eval(std::move(values));
        // Include both attention kernels and the gapped QKV layout. The
        // first 27 layers use block attention and the suffix uses a vector.
        cache.origin = Ring::capacity - Ring::reserve;
        Query wrap{cache, embed(Ids(Ring::reserve, 0)), 1, &prompt_, 5, 5};
        mx::eval(mx::argmax(forward({&wrap, 1}), -1));
        cache.reset();
    }
}

unsigned Qwen::next_rows(const Sequence& s, unsigned samples, bool confirm) const {
    // Predict the actual projection size, excluding cached bidirectional
    // audio rows and the gapped text prefix. No tensors are materialized.
    bool preview = !confirm && samples < window_size && s.previews;
    int frames = MelWindow::columns(int(samples));
    if (preview && s.attention.offset < frames) frames -= s.attention.offset;
    auto skip = preview && m4_ ? s.snapshot.offset : 0;
    auto draft = std::min<std::size_t>(8, s.last.size() - s.stable.size());
    return unsigned(frames + vocab_.tail.size() + s.stable.size() - skip + draft);
}

Query Qwen::prefill(Round& r, array features) {
    auto& s = r.seq;
    const bool seal = r.pcm.size() == window_size;
    bool preview = !r.confirm && !seal && s.previews;
    s.cache.offset = s.preview_end ? s.preview_end : s.audio_end;
    std::vector<array> parts;
    if (!s.cache.offset) {
        if (prompt_.offset && !s.replay) {
            s.cache.ensure(prompt_.offset);
            for (int i = 0; i < Ring::layers; ++i) {
                const auto& [k, v] = prompt_.kv[i];
                s.cache.append(i, k, v);
            }
            s.cache.offset = prompt_.offset;
        } else
            parts.push_back(embed(vocab_.head));
        s.audio_end = int(vocab_.head.size());
    }
    // Unprepared overlap must be replayed before the first live acoustic row.
    for (int i = 2 - s.replay; i < 2; ++i) {
        parts.push_back(s.history.at(i));
        s.audio_end += s.history[i].shape(0);
        r.replayed += s.history[i].shape(0);
    }
    s.replay = 0;
    parts.push_back(features);
    auto past = preview && m4_ && s.snapshot.offset ? &s.snapshot : nullptr;
    s.approximate = past || (preview && s.attention.offset);
    int skipped = past ? past->offset : 0;
    if (skipped > int(s.stable.size())) throw std::logic_error("Invalid preview prefix");
    s.text_start =
        (s.preview_end ? s.preview_end : s.audio_end) + features.shape(0) + int(vocab_.tail.size());
    r.tokens = s.stable;
    int draft = std::min(8, int(s.last.size() - s.stable.size()));
    r.draft.assign(s.last.begin() + s.stable.size(), s.last.begin() + s.stable.size() + draft);
    Ids input = vocab_.tail;
    input.insert(input.end(), s.stable.begin() + skipped, s.stable.end());
    input.insert(input.end(), r.draft.begin(), r.draft.end());
    parts.push_back(embed(input));
    if (seal && !r.final) {
        s.history.push_back(features);
        if (s.history.size() > 2) s.history.pop_front();
        s.audio_end += features.shape(0);
        s.mel.reset();
        s.conv.reset();
        s.previous.clear();
    } else if (s.previews && r.confirm && !r.final)
        s.preview_end = s.audio_end + features.shape(0);
    return {s.cache,
            pack(parts),
            draft + 1,
            past,
            s.text_start - s.cache.offset,
            s.text_start - s.snapshot_start};
}

int Qwen::step(std::span<Round* const> rounds) {
    std::vector<Round*> fresh;
    bool ranked = false;
    for (auto* r : rounds) {
        if (r->first) fresh.push_back(r);
        ranked |= r->seq.fusion != 0;
    }
    auto features = fresh.empty() ? std::vector<array>{} : encode(fresh);
    std::size_t index = 0;
    std::vector<Query> queries;
    int count = 0, prefill_rows = 0;
    for (auto* r : rounds) {
        if (r->first)
            queries.push_back(prefill(*r, features.at(index++)));
        else {
            Ids input{r->tokens.back()};
            input.insert(input.end(), r->draft.begin(), r->draft.end());
            queries.push_back({r->seq.cache, embed(input), int(input.size())});
        }
        count += queries.back().count;
        if (r->first) prefill_rows += queries.back().x.shape(0);
    }
    auto logits = forward(queries);
    Ids predictions;
    std::vector<Row> scores;
    if (ranked) {
        auto values = mx::astype(logits, mx::float32);
        auto ids = mx::contiguous(mx::slice(mx::argpartition(-values, 4, -1), {0, 0}, {count, 5}));
        auto lp =
            mx::contiguous(mx::take_along_axis(values, ids, -1) - mx::logsumexp(values, -1, true));
        mx::eval(ids, lp);
        auto* tokens = ids.data<std::uint32_t>();
        auto* probs = lp.data<float>();
        for (int i = 0; i < count; ++i) {
            Row row;
            for (auto& pair : row) pair = {int(*tokens++), *probs++};
            std::sort(row.begin(), row.end(), [](auto a, auto b) {
                return a.second == b.second ? a.first < b.first : a.second > b.second;
            });
            scores.push_back(row);
            predictions.push_back(row[0].first);
        }
    } else {
        auto next = mx::argmax(logits, -1);
        mx::eval(next);
        auto* ids = next.data<std::uint32_t>();
        predictions.assign(ids, ids + count);
    }
    std::size_t offset = 0;
    for (auto* r : rounds) {
        auto n = r->draft.size() + 1;
        std::span<const Row> rows;
        if (r->seq.fusion) rows = std::span(scores).subspan(offset, n);
        advance(*r, std::span(predictions).subspan(offset, n), rows);
        offset += n;
    }
    return prefill_rows;
}

void Qwen::advance(Round& r, std::span<const int> predictions, std::span<const Row> rows) {
    auto& s = r.seq;
    auto eos = [&](int id) {
        return std::find(vocab_.eos.begin(), vocab_.eos.end(), id) != vocab_.eos.end();
    };
    std::size_t accepted = 0;
    while (accepted < r.draft.size() && !eos(predictions[accepted]) &&
           predictions[accepted] == r.draft[accepted])
        ++accepted;
    if (r.first) {
        r.first = false;
        r.accepted = accepted;
        if (!s.fusion && m4_) r.remaining.assign(r.draft.begin() + accepted, r.draft.end());
    } else if (!r.draft.empty()) {
        r.retry_tokens += r.draft.size();
        r.retry_accepted += accepted;
    }
    if (s.fusion) r.rows.insert(r.rows.end(), rows.begin(), rows.begin() + accepted + 1);
    r.tokens.insert(r.tokens.end(), r.draft.begin(), r.draft.begin() + accepted);
    s.cache.offset -= int(r.draft.size() - accepted);
    r.draft.clear();
    int next = predictions[accepted];
    if (eos(next)) return complete(r, false);
    r.tokens.push_back(next);
    std::size_t generated = r.tokens.size() - s.stable.size();
    if (generated >= 48) return complete(r, true);
    // After a local insertion/deletion the old proposal can match again.
    // It is always verified with the new audio and cropped on the first miss.
    if (generated - r.accepted >= 2 && generated - r.accepted <= 3) {
        for (std::size_t i = 0; i < std::min<std::size_t>(3, r.remaining.size()); ++i) {
            if (r.remaining[i] != next) continue;
            auto n = std::min<std::size_t>({3, 47 - generated, r.remaining.size() - i - 1});
            if (n >= 2) {
                r.draft.assign(r.remaining.begin() + i + 1, r.remaining.begin() + i + 1 + n);
                r.remaining.clear();
            }
            break;
        }
    }
    // On a partial utterance the previous final stop often moves past the
    // next word. Verify it and the following prediction in one vector pass.
    // This is only a proposal: a mismatch crops its KV in advance() above.
    if (m4_ && !s.fusion && r.draft.empty() && generated < 47 && !s.last.empty() &&
        next != s.last.back()) {
        auto id = s.last.back();
        const auto& piece = vocab_.pieces.at(id);
        if (piece == "。" || piece == "." || piece == "？" || piece == "?" || piece == "！" ||
            piece == "!")
            r.draft.push_back(id);
    }
}

void Qwen::complete(Round& r, bool limited) {
    auto& s = r.seq;
    auto cut = s.stable.size();
    if (r.final)
        cut = r.tokens.size();
    else if (r.confirm && r.tokens.size() > cut + 4)
        cut = r.tokens.size() - 4;
    if (s.fusion) fuse(r, limited ? 0 : cut - s.stable.size());
    if (r.confirm) {
        s.snapshot = {};
        if (m4_ && !r.final && s.previews && !limited && r.tokens.size() > 12) {
            s.snapshot_start = s.text_start;
            s.snapshot = s.cache.snapshot(s.text_start, int(r.tokens.size()) - 12);
        }
    }
    if (!r.final)
        while (cut > s.stable.size() && !vocab_.complete(r.tokens, cut)) --cut;
    s.stable.assign(r.tokens.begin(), r.tokens.begin() + cut);
    s.last = std::move(r.tokens);
    s.cache.offset = s.preview_end ? s.preview_end : s.audio_end;
    if (r.pcm.size() == window_size && !r.final) {
        s.boundaries.push_back(lexical_length(vocab_.decode(s.last)));
        if (s.boundaries.size() > 3) s.boundaries.pop_front();
    }
    r.result = Transcript{vocab_.decode(Ids(s.last.begin() + s.hidden, s.last.end())),
                          vocab_.decode(Ids(s.stable.begin() + s.hidden, s.stable.end())), limited};
}

// Posterior fusion is opt-in per connection. Only vote on the newly
// committable suffix, and validate at most one substitution against its
// next one or two tokens under the current acoustic context.
void Qwen::fuse(Round& r, std::size_t count) {
    auto& s = r.seq;
    auto first = s.stable.size();
    Hypothesis raw{r.tokens, first, {r.rows.begin(), r.rows.begin() + (r.tokens.size() - first)}};
    double gain = 0;
    std::size_t chosen = 0;
    int alternate = -1;
    for (std::size_t i = 0; i < count; ++i) {
        auto pos = first + i;
        std::vector<const Row*> past;
        for (const auto& h : s.hypotheses)
            if (pos >= h.start && pos < h.ids.size() &&
                std::equal(r.tokens.begin(), r.tokens.begin() + pos, h.ids.begin()))
                past.push_back(&h.rows.at(pos - h.start));
        if (past.size() < 2) continue;
        auto mass = [&](auto item) {
            double p = 2 * std::exp(double(item.second));
            for (auto* row : past)
                for (auto [token, lp] : *row)
                    if (token == item.first) p += std::exp(double(lp));
            return p;
        };
        auto greedy = r.rows.at(i)[0];
        for (auto entry : r.rows[i]) {
            auto [id, lp] = entry;
            if (id == greedy.first || lp < greedy.second - 3 ||
                std::find(vocab_.eos.begin(), vocab_.eos.end(), id) != vocab_.eos.end() ||
                std::none_of(
                    past.begin(), past.end(), [&](auto* row) { return row->front().first == id; }))
                continue;
            auto score = std::log(mass(entry) / mass(greedy));
            if (score > gain) {
                chosen = i;
                gain = score;
                alternate = id;
            }
        }
    }
    if (alternate >= 0) {
        Ids candidate(r.tokens.begin() + first, r.tokens.end());
        candidate[chosen] = alternate;
        if (vocab_.complete(candidate, count) && vocab_.complete(candidate, candidate.size()) &&
            vocab_.decode(candidate).find("\xef\xbf\xbd") == std::string::npos) {
            Ids input{alternate}, anchor;
            float original = 0;
            for (auto i = chosen + 1; i < std::min(chosen + 3, r.rows.size()); ++i) {
                auto [token, lp] = r.rows[i][0];
                anchor.push_back(token);
                original += lp;
                if (i == chosen + 1 && i + 1 < r.rows.size()) input.push_back(token);
            }
            // The old mutable text KV is dead when this round completes.
            // Reuse it for validation without touching the acoustic prefix.
            s.cache.offset = s.text_start + int(first + chosen);
            Query q{s.cache, embed(input), int(anchor.size())};
            auto logits = mx::astype(forward({&q, 1}), mx::float32);
            auto ids = array(anchor.begin(), {int(anchor.size()), 1});
            auto lp = mx::take_along_axis(logits, ids, -1) - mx::logsumexp(logits, -1, true);
            if (gain + mx::sum(lp).item<float>() > original) r.tokens[first + chosen] = alternate;
        }
    }
    s.hypotheses.push_back(std::move(raw));
    if (s.hypotheses.size() > s.fusion) s.hypotheses.pop_front();
}
} // namespace voxstreamkit::asr
