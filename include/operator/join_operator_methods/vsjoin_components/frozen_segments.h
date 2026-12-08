#pragma once

#include "operator/join_operator_methods/concurrent_range_hnsw.h"
#include "operator/join_operator_methods/join_record_blocks.h"
#include "operator/join_operator_methods/vsjoin_components/quantized_range.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>

namespace sageFlow::join_detail {

// Reusable PDX-tiled early-exit scan over a packed QuantizedRange + entries + times.
inline void scanQuantizedEntries(Probe& probe,
                                 const std::vector<Entry>& entries,
                                 const std::vector<int64_t>& times,
                                 const QuantizedRange& qrange,
                                 QuantizedQuery& query,
                                 uint64_t& screened,
                                 uint64_t& rejected) {
    if (entries.empty()) {
        return;
    }
    const bool packed = query.prepare(qrange);
    if (!packed) {
        for (const auto& item : entries) {
            probe.verify(item);
        }
        return;
    }
    constexpr size_t kBlockRows = QuantizedRange::kBlockRows;
    constexpr size_t kTileDims = QuantizedRange::kTileDims;
    const size_t n = entries.size();
    const size_t dim = static_cast<size_t>(qrange.dimensions);
    const size_t ntiles = qrange.numTiles();
    const int8_t* tiled_base = qrange.tiled_codes.data();
    const int8_t* qcodes = query.codes.data();
    const uint32_t limit_u32 = query.scaled_limit_u32;

    uint64_t range_screened = 0;
    uint64_t range_rejected = 0;
    bool bypass_quant = false;

    size_t block_offset = 0;
    for (size_t base = 0; base < n; base += kBlockRows) {
        const size_t rows = std::min(kBlockRows, n - base);
        const size_t block_bytes = rows * dim;

        if (bypass_quant) {
            for (size_t r = 0; r < rows; ++r) {
                const auto& item = entries[base + r];
                const auto ts = times[base + r];
                if (item.sequence < probe.sequence && ts >= probe.lo && ts <= probe.hi) {
                    probe.verify(item);
                }
            }
            block_offset += block_bytes;
            continue;
        }

        uint16_t active_mask = 0;
        uint32_t partial[kBlockRows];
        for (size_t r = 0; r < rows; ++r) {
            const auto& item = entries[base + r];
            const auto ts = times[base + r];
            if (item.sequence < probe.sequence && ts >= probe.lo && ts <= probe.hi) {
                active_mask |= static_cast<uint16_t>(1U << r);
                partial[r] = 0;
                ++screened;
                ++range_screened;
            }
        }
        if (active_mask == 0) {
            block_offset += block_bytes;
            continue;
        }

        size_t tile_offset = block_offset;
        for (size_t t = 0; t < ntiles && active_mask != 0; ++t) {
            const size_t d0 = t * kTileDims;
            const size_t dlen = std::min(kTileDims, dim - d0);
            const int8_t* qtile = qcodes + d0;
            const int8_t* rtile_base = tiled_base + tile_offset;
            uint16_t mask = active_mask;
            while (mask != 0) {
                const unsigned r = static_cast<unsigned>(__builtin_ctz(mask));
                mask &= static_cast<uint16_t>(mask - 1);
                partial[r] += quantizedSquaredLowerBoundChunk(qtile, rtile_base + r * dlen, dlen);
                if (partial[r] > limit_u32) {
                    active_mask &= static_cast<uint16_t>(~(1U << r));
                    ++rejected;
                    ++range_rejected;
                }
            }
            tile_offset += rows * dlen;
        }

        while (active_mask != 0) {
            const unsigned r = static_cast<unsigned>(__builtin_ctz(active_mask));
            active_mask &= static_cast<uint16_t>(active_mask - 1);
            probe.verify(entries[base + r]);
        }

        if (n >= 64 && range_screened >= 24 && range_rejected * 4 < range_screened) {
            bypass_quant = true;
        }
        block_offset += block_bytes;
    }
}

// ============================================================================
// FrozenIvfSegment: Immutable lock-free IVF segment with optional PDX quantized
// cluster scanning and exact triangle-inequality cluster pruning.
// Built once in the background rebuilder, published via GenerationEBR, dropped
// whole in O(1) when max_time < window_lower_bound (0 tombstones).
// ============================================================================
struct FrozenIvfSegment {
    struct Cluster {
        std::vector<Entry> entries;
        std::vector<int64_t> times;
        QuantizedRange quantized;
        double max_radius = 0.0;
        int64_t min_time = kMaxTime;
        int64_t max_time = kMinTime;
    };

    std::vector<Cluster> clusters;
    std::vector<float> centroids;  // Flat contiguous k * dim float32 matrix
    std::vector<Record> fallback_centroids;
    int dim = 0;
    bool fast_f32 = false;
    bool use_quantized = false;
    int64_t min_time = kMaxTime;
    int64_t max_time = kMinTime;
    size_t total_records = 0;
    size_t auto_nprobes = 0;  // Non-zero overrides caller nprobes in ADAPTIVE mode

    FrozenIvfSegment(std::vector<Entry> records, size_t target_nlist, bool pack_quantized)
        : use_quantized(pack_quantized), total_records(records.size()) {
        if (records.empty()) {
            return;
        }
        for (const auto& e : records) {
            min_time = std::min(min_time, e.record->timestamp_);
            max_time = std::max(max_time, e.record->timestamp_);
        }
        // Check uniform Float32 layout
        const int d0 = records.front().record->data_.dim_;
        bool uniform_f32 = (d0 > 0 && records.front().record->data_.type_ == DataType::Float32);
        if (uniform_f32) {
            for (const auto& e : records) {
                if (e.record->data_.type_ != DataType::Float32 || e.record->data_.dim_ != d0) {
                    uniform_f32 = false;
                    break;
                }
            }
        }
        dim = d0;
        fast_f32 = uniform_f32;

        // Determine number of clusters
        const size_t k = (records.size() < 32 || target_nlist <= 1)
            ? 1
            : std::clamp<size_t>(target_nlist, 2, std::max<size_t>(2, records.size() / 8));

        if (k == 1 || !fast_f32) {
            // Single cluster (or non-Float32 fallback)
            clusters.resize(1);
            auto& c = clusters[0];
            c.entries = std::move(records);
            c.times.reserve(c.entries.size());
            for (const auto& e : c.entries) {
                c.times.push_back(e.record->timestamp_);
                c.min_time = std::min(c.min_time, e.record->timestamp_);
                c.max_time = std::max(c.max_time, e.record->timestamp_);
            }
            c.max_radius = std::numeric_limits<double>::infinity();
            if (use_quantized) {
                c.quantized.pack(c.entries);
            }
            return;
        }

        // Fast deterministic strided seeding + 2 Lloyd k-means iterations in Float32 NEON
        std::sort(records.begin(), records.end(),
                  [](const Entry& a, const Entry& b) { return a.sequence < b.sequence; });
        const size_t n = records.size();
        const size_t udim = static_cast<size_t>(dim);
        centroids.resize(k * udim);
        for (size_t c = 0; c < k; ++c) {
            const float* src = reinterpret_cast<const float*>(records[c * n / k].record->data_.data_.get());
            std::memcpy(centroids.data() + c * udim, src, udim * sizeof(float));
        }

        std::vector<uint32_t> assign(n, 0);
        std::vector<double> sums(k * udim, 0.0);
        std::vector<size_t> counts(k, 0);

        constexpr int kLloydIters = 2;
        for (int iter = 0; iter < kLloydIters; ++iter) {
            std::fill(sums.begin(), sums.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0);
            for (size_t i = 0; i < n; ++i) {
                const float* v = reinterpret_cast<const float*>(records[i].record->data_.data_.get());
                uint32_t best = 0;
                float best_d2 = std::numeric_limits<float>::infinity();
                for (size_t c = 0; c < k; ++c) {
                    const float d2 = squaredL2F32Fast(v, centroids.data() + c * udim, dim);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best = static_cast<uint32_t>(c);
                    }
                }
                assign[i] = best;
                ++counts[best];
                double* dst = sums.data() + static_cast<size_t>(best) * udim;
                for (size_t j = 0; j < udim; ++j) {
                    dst[j] += static_cast<double>(v[j]);
                }
            }
            for (size_t c = 0; c < k; ++c) {
                if (counts[c] > 0) {
                    const double inv = 1.0 / static_cast<double>(counts[c]);
                    float* dst = centroids.data() + c * udim;
                    const double* src = sums.data() + c * udim;
                    for (size_t j = 0; j < udim; ++j) {
                        dst[j] = static_cast<float>(src[j] * inv);
                    }
                }
            }
        }

        // Final assignment + exact max_radius per cluster
        std::vector<Cluster> raw_clusters(k);
        for (size_t i = 0; i < n; ++i) {
            const float* v = reinterpret_cast<const float*>(records[i].record->data_.data_.get());
            uint32_t best = 0;
            float best_d2 = std::numeric_limits<float>::infinity();
            for (size_t c = 0; c < k; ++c) {
                const float d2 = squaredL2F32Fast(v, centroids.data() + c * udim, dim);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = static_cast<uint32_t>(c);
                }
            }
            auto& cl = raw_clusters[best];
            const double exact_d = std::sqrt(squaredL2Float32(v, centroids.data() + static_cast<size_t>(best) * udim, dim));
            cl.max_radius = std::max(cl.max_radius, exact_d);
            const auto ts = records[i].record->timestamp_;
            cl.min_time = std::min(cl.min_time, ts);
            cl.max_time = std::max(cl.max_time, ts);
            cl.times.push_back(ts);
            cl.entries.push_back(std::move(records[i]));
        }

        // Compact away empty clusters and pack PDX quantized ranges
        std::vector<float> compact_centroids;
        compact_centroids.reserve(k * udim);
        clusters.reserve(k);
        for (size_t c = 0; c < k; ++c) {
            if (raw_clusters[c].entries.empty()) {
                continue;
            }
            if (use_quantized) {
                raw_clusters[c].quantized.pack(raw_clusters[c].entries);
            }
            clusters.push_back(std::move(raw_clusters[c]));
            compact_centroids.insert(compact_centroids.end(),
                                     centroids.begin() + static_cast<ptrdiff_t>(c * udim),
                                     centroids.begin() + static_cast<ptrdiff_t>((c + 1) * udim));
        }
        centroids = std::move(compact_centroids);
    }

    void probeSegment(Probe& probe, size_t nprobes, double exact_radius,
                      QuantizedQuery& qquery, uint64_t& screened, uint64_t& rejected) const {
        if (clusters.empty() || min_time > probe.hi || max_time < probe.lo) {
            return;
        }
        const size_t k = clusters.size();
        if (k == 1 || !fast_f32 || probe.record.data_.type_ != DataType::Float32 || probe.record.data_.dim_ != dim) {
            for (const auto& cl : clusters) {
                if (cl.min_time > probe.hi || cl.max_time < probe.lo) {
                    continue;
                }
                if (use_quantized) {
                    scanQuantizedEntries(probe, cl.entries, cl.times, cl.quantized, qquery, screened, rejected);
                } else {
                    for (const auto& item : cl.entries) {
                        probe.verify(item);
                    }
                }
            }
            return;
        }

        const float* qvec = reinterpret_cast<const float*>(probe.record.data_.data_.get());
        const size_t udim = static_cast<size_t>(dim);
        // Stack-allocated fast path for k <= 64
        std::pair<float, uint32_t> stack_buf[64];
        std::vector<std::pair<float, uint32_t>> heap_buf;
        std::pair<float, uint32_t>* dists = stack_buf;
        if (k > 64) {
            heap_buf.resize(k);
            dists = heap_buf.data();
        }
        for (size_t c = 0; c < k; ++c) {
            dists[c] = {squaredL2F32Fast(qvec, centroids.data() + c * udim, dim), static_cast<uint32_t>(c)};
        }

        const size_t eff_nprobes = auto_nprobes > 0 ? auto_nprobes : nprobes;
        const size_t limit = std::min(k, std::max<size_t>(1, eff_nprobes));
        if (limit < k) {
            std::partial_sort(dists, dists + limit, dists + k,
                              [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        const bool finite_radius = std::isfinite(exact_radius);
        for (size_t i = 0; i < limit; ++i) {
            const uint32_t cid = dists[i].second;
            const auto& cl = clusters[cid];
            if (cl.min_time > probe.hi || cl.max_time < probe.lo) {
                continue;
            }
            // Exact triangle-inequality cluster skip
            if (finite_radius && std::isfinite(cl.max_radius)) {
                const double to_center = std::sqrt(static_cast<double>(dists[i].first));
                const double margin = (to_center + cl.max_radius + exact_radius + 1.0) * 1e-4;
                if (to_center - cl.max_radius > exact_radius + margin) {
                    continue;
                }
            }
            if (use_quantized) {
                scanQuantizedEntries(probe, cl.entries, cl.times, cl.quantized, qquery, screened, rejected);
            } else {
                for (const auto& item : cl.entries) {
                    probe.verify(item);
                }
            }
        }
    }
};

// ============================================================================
// FrozenHnswSegment: Immutable, 100% lock-free CSR-layout HNSW segment.
// Built single-threaded in the background rebuilder from compacted L1 ranges,
// published atomically via GenerationEBR, and dropped whole in O(1) on expiry.
// Zero per-node locks, zero tombstones, contiguous vector + CSR edge arrays.
// ============================================================================
struct FrozenHnswSegment {
    static constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();
    static constexpr size_t kLinearCutoff = 64;

    struct DistId {
        float dist;
        uint32_t id;
    };
    struct MinDistCmp {
        bool operator()(const DistId& a, const DistId& b) const { return a.dist > b.dist; }
    };
    struct MaxDistCmp {
        bool operator()(const DistId& a, const DistId& b) const { return a.dist < b.dist; }
    };

    std::vector<Entry> entries;
    std::vector<int64_t> times;
    std::vector<float> vectors;      // Contiguous N * dim float32 matrix (zero pointer chasing)
    QuantizedRange quantized;        // Optional quantized screening codes (when layout == QUANTIZED)
    std::vector<uint32_t> l0_offsets;
    std::vector<uint32_t> l0_neighbors;
    std::vector<int> levels;
    // Upper layers [1..max_level]: sparse per-node CSR via small vector per level
    std::vector<std::vector<std::vector<uint32_t>>> upper_layers;
    uint32_t entry_point = kInvalidId;
    int max_level = -1;
    int dim = 0;
    bool fast_f32 = false;
    bool use_quantized = false;
    int64_t min_time = kMaxTime;
    int64_t max_time = kMinTime;

    FrozenHnswSegment(std::vector<Entry> records, int m, int ef_construction, bool pack_quantized)
        : entries(std::move(records)), use_quantized(pack_quantized) {
        const size_t n = entries.size();
        if (n == 0) {
            return;
        }
        times.reserve(n);
        for (const auto& e : entries) {
            const auto ts = e.record->timestamp_;
            times.push_back(ts);
            min_time = std::min(min_time, ts);
            max_time = std::max(max_time, ts);
        }

        const int d0 = entries.front().record->data_.dim_;
        bool uniform_f32 = (d0 > 0 && entries.front().record->data_.type_ == DataType::Float32);
        if (uniform_f32) {
            for (const auto& e : entries) {
                if (e.record->data_.type_ != DataType::Float32 || e.record->data_.dim_ != d0) {
                    uniform_f32 = false;
                    break;
                }
            }
        }
        dim = d0;
        fast_f32 = uniform_f32;
        if (fast_f32) {
            const size_t udim = static_cast<size_t>(dim);
            vectors.resize(n * udim);
            for (size_t i = 0; i < n; ++i) {
                std::memcpy(vectors.data() + i * udim,
                            entries[i].record->data_.data_.get(),
                            udim * sizeof(float));
            }
        }
        if (use_quantized) {
            quantized.pack(entries);
        }
        if (n <= kLinearCutoff) {
            return;
        }

        // Single-threaded lock-free HNSW graph construction -> compact CSR freeze
        const size_t m_max = static_cast<size_t>(std::max(2, m));
        const size_t m_max0 = static_cast<size_t>(std::max(4, m * 2));
        const size_t ef_c = static_cast<size_t>(std::max(8, ef_construction));
        const double level_mult = 1.0 / std::log(static_cast<double>(m_max));

        std::vector<std::vector<uint32_t>> tmp_l0(n);
        levels.resize(n, 0);
        for (size_t i = 0; i < n; ++i) {
            tmp_l0[i].reserve(m_max0 + 1);
            uint64_t x = entries[i].record->uid_ * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            const double u = std::max(1e-12, static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0));
            levels[i] = std::min(16, static_cast<int>(-std::log(u) * level_mult));
        }
        int global_max_lv = 0;
        for (int lv : levels) {
            global_max_lv = std::max(global_max_lv, lv);
        }
        upper_layers.resize(static_cast<size_t>(global_max_lv));
        for (int lv = 0; lv < global_max_lv; ++lv) {
            upper_layers[static_cast<size_t>(lv)].resize(n);
        }

        ComputeEngine engine;
        auto pairDist = [&](uint32_t a, uint32_t b) -> float {
            if (fast_f32) {
                const size_t udim = static_cast<size_t>(dim);
                return squaredL2F32Fast(vectors.data() + static_cast<size_t>(a) * udim,
                                        vectors.data() + static_cast<size_t>(b) * udim,
                                        dim);
            }
            const double d = engine.EuclideanDistance(entries[a].record->data_, entries[b].record->data_);
            return static_cast<float>(d * d);
        };

        auto tieHash = [](uint32_t a, uint32_t b) -> uint32_t {
            uint32_t x = (a * 2654435761U) ^ (b * 2246822519U);
            x ^= x >> 16;
            return x;
        };

        auto selectHeuristic = [&](std::vector<DistId>& cands, size_t max_deg,
                                   std::vector<uint32_t>& out, uint32_t anchor, uint32_t preferred) {
            out.clear();
            if (cands.size() <= max_deg) {
                out.reserve(cands.size());
                for (const auto& c : cands) out.push_back(c.id);
                return;
            }
            std::sort(cands.begin(), cands.end(), [&](const DistId& a, const DistId& b) {
                if (a.dist != b.dist) return a.dist < b.dist;
                if (a.id == preferred) return true;
                if (b.id == preferred) return false;
                return tieHash(anchor, a.id) < tieHash(anchor, b.id);
            });
            std::vector<DistId> discarded;
            discarded.reserve(cands.size());
            out.reserve(max_deg);
            for (const auto& c : cands) {
                if (out.size() >= max_deg) break;
                bool good = true;
                for (uint32_t ex : out) {
                    const float d_ex = pairDist(c.id, ex);
                    if (d_ex < c.dist || (c.dist == 0.0f && d_ex == 0.0f)) {
                        good = false;
                        break;
                    }
                }
                if (good) out.push_back(c.id);
                else discarded.push_back(c);
            }
            for (const auto& c : discarded) {
                if (out.size() >= max_deg) break;
                out.push_back(c.id);
            }
        };

        VisitedTable visited;
        std::vector<DistId> layer_cands;
        std::vector<uint32_t> selected;
        std::vector<DistId> prune_cands;
        std::vector<uint32_t> pruned;

        entry_point = 0;
        max_level = levels[0];

        for (uint32_t id = 1; id < static_cast<uint32_t>(n); ++id) {
            const int lv = levels[id];
            uint32_t curr_obj = entry_point;
            float curr_dist = pairDist(id, curr_obj);

            for (int lc = max_level; lc > lv; --lc) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    const auto& nbs = upper_layers[static_cast<size_t>(lc - 1)][curr_obj];
                    for (uint32_t nb : nbs) {
                        const float d = pairDist(id, nb);
                        if (d < curr_dist) {
                            curr_dist = d;
                            curr_obj = nb;
                            changed = true;
                        }
                    }
                }
            }

            const int top_lc = std::min(lv, max_level);
            for (int lc = top_lc; lc >= 0; --lc) {
                const size_t max_deg = (lc == 0) ? m_max0 : m_max;
                visited.prepare(n);
                visited.visit(curr_obj);

                std::priority_queue<DistId, std::vector<DistId>, MinDistCmp> cands;
                std::priority_queue<DistId, std::vector<DistId>, MaxDistCmp> top;
                const float ep_d = pairDist(id, curr_obj);
                cands.push({ep_d, curr_obj});
                top.push({ep_d, curr_obj});

                while (!cands.empty()) {
                    const DistId cur = cands.top();
                    if (cur.dist > top.top().dist && top.size() >= ef_c) break;
                    cands.pop();
                    const auto& nbs = (lc == 0) ? tmp_l0[cur.id] : upper_layers[static_cast<size_t>(lc - 1)][cur.id];
                    for (uint32_t nb : nbs) {
                        if (!visited.visit(nb)) continue;
                        const float d = pairDist(id, nb);
                        if (top.size() < ef_c || d < top.top().dist) {
                            cands.push({d, nb});
                            top.push({d, nb});
                            if (top.size() > ef_c) top.pop();
                        }
                    }
                }

                layer_cands.clear();
                layer_cands.reserve(top.size());
                while (!top.empty()) {
                    layer_cands.push_back(top.top());
                    top.pop();
                }
                for (const auto& c : layer_cands) {
                    if (c.dist < curr_dist) {
                        curr_dist = c.dist;
                        curr_obj = c.id;
                    }
                }

                selectHeuristic(layer_cands, max_deg, selected, id, kInvalidId);
                if (lc == 0) {
                    tmp_l0[id] = selected;
                } else {
                    upper_layers[static_cast<size_t>(lc - 1)][id] = selected;
                }

                for (uint32_t nb : selected) {
                    auto& nlinks = (lc == 0) ? tmp_l0[nb] : upper_layers[static_cast<size_t>(lc - 1)][nb];
                    if (std::find(nlinks.begin(), nlinks.end(), id) != nlinks.end()) continue;
                    if (nlinks.size() < max_deg) {
                        nlinks.push_back(id);
                    } else {
                        prune_cands.clear();
                        prune_cands.reserve(nlinks.size() + 1);
                        prune_cands.push_back({pairDist(nb, id), id});
                        for (uint32_t other : nlinks) {
                            prune_cands.push_back({pairDist(nb, other), other});
                        }
                        selectHeuristic(prune_cands, max_deg, pruned, nb, id);
                        nlinks.swap(pruned);
                    }
                }
            }

            if (lv > max_level) {
                entry_point = id;
                max_level = lv;
            }
        }

        // Pack layer-0 into flat contiguous CSR arrays for zero-pointer-chasing queries
        l0_offsets.resize(n + 1, 0);
        size_t total_edges = 0;
        for (size_t i = 0; i < n; ++i) {
            l0_offsets[i] = static_cast<uint32_t>(total_edges);
            total_edges += tmp_l0[i].size();
        }
        l0_offsets[n] = static_cast<uint32_t>(total_edges);
        l0_neighbors.reserve(total_edges);
        for (size_t i = 0; i < n; ++i) {
            l0_neighbors.insert(l0_neighbors.end(), tmp_l0[i].begin(), tmp_l0[i].end());
        }
    }

    void rangeSearch(Probe& probe, int ef_search, QuantizedQuery& qquery,
                     uint64_t& screened, uint64_t& rejected) const {
        const size_t n = entries.size();
        if (n == 0 || min_time > probe.hi || max_time < probe.lo) {
            return;
        }
        if (n <= kLinearCutoff || entry_point == kInvalidId) {
            if (use_quantized) {
                scanQuantizedEntries(probe, entries, times, quantized, qquery, screened, rejected);
            } else {
                for (const auto& item : entries) {
                    probe.verify(item);
                }
            }
            return;
        }

        const bool q_f32 = fast_f32 && probe.record.data_.type_ == DataType::Float32 && probe.record.data_.dim_ == dim;
        const float* qvec = q_f32 ? reinterpret_cast<const float*>(probe.record.data_.data_.get()) : nullptr;
        const size_t udim = static_cast<size_t>(dim);
        ComputeEngine fallback_engine;

        const bool quant_ready = use_quantized && q_f32 && !quantized.codes.empty() && qquery.prepare(quantized);
        const int8_t* qcodes = quant_ready ? qquery.codes.data() : nullptr;
        const int8_t* row_codes = quant_ready ? quantized.codes.data() : nullptr;
        const uint32_t limit_u32 = quant_ready ? qquery.scaled_limit_u32 : 0;

        auto distTo = [&](uint32_t id) -> float {
            if (q_f32) {
                return squaredL2F32Fast(qvec, vectors.data() + static_cast<size_t>(id) * udim, dim);
            }
            const double d = fallback_engine.EuclideanDistance(probe.record.data_, entries[id].record->data_);
            return static_cast<float>(d * d);
        };

        // Phase 1: Lock-free greedy descent on upper layers
        uint32_t curr_obj = entry_point;
        float curr_dist = distTo(curr_obj);
        for (int lc = max_level; lc >= 1; --lc) {
            bool changed = true;
            const auto& layer = upper_layers[static_cast<size_t>(lc - 1)];
            while (changed) {
                changed = false;
                for (uint32_t nb : layer[curr_obj]) {
                    const float d = distTo(nb);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        // Phase 2: Lock-free CSR layer-0 threshold-aware range search
        const float radius_sq_margin = std::isfinite(probe.reject_above)
            ? static_cast<float>(probe.reject_above * 1.005 + 1e-4)
            : std::numeric_limits<float>::infinity();

        auto& visited = threadVisitedTable();
        visited.prepare(n);
        visited.visit(curr_obj);

        std::priority_queue<DistId, std::vector<DistId>, MinDistCmp> candidates;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistCmp> top_results;
        candidates.push({curr_dist, curr_obj});
        top_results.push({curr_dist, curr_obj});

        auto maybeVerify = [&](uint32_t id, float d2) {
            const auto ts = times[id];
            if (ts < probe.lo || ts > probe.hi || entries[id].sequence >= probe.sequence) {
                return;
            }
            if (d2 > radius_sq_margin) {
                return;
            }
            if (quant_ready) {
                ++screened;
                const uint32_t lb = quantizedSquaredLowerBound(qcodes, row_codes + static_cast<size_t>(id) * udim, udim);
                if (lb > limit_u32) {
                    ++rejected;
                    return;
                }
            }
            probe.verify(entries[id]);
        };

        maybeVerify(curr_obj, curr_dist);
        const size_t ef = static_cast<size_t>(std::max(8, ef_search));

        while (!candidates.empty()) {
            const DistId cur = candidates.top();
            const float lower_bound = top_results.size() >= ef
                ? std::max(top_results.top().dist, radius_sq_margin)
                : std::numeric_limits<float>::infinity();
            if (cur.dist > lower_bound) {
                break;
            }
            candidates.pop();

            const uint32_t begin = l0_offsets[cur.id];
            const uint32_t end = l0_offsets[cur.id + 1];
            for (uint32_t e = begin; e < end; ++e) {
                const uint32_t nb = l0_neighbors[e];
                if (!visited.visit(nb)) {
                    continue;
                }
                if (q_f32 && e + 1 < end) {
                    __builtin_prefetch(vectors.data() + static_cast<size_t>(l0_neighbors[e + 1]) * udim, 0, 1);
                }
                const float d = distTo(nb);
                const float bound = top_results.size() >= ef
                    ? std::max(top_results.top().dist, radius_sq_margin)
                    : std::numeric_limits<float>::infinity();
                if (d <= bound) {
                    candidates.push({d, nb});
                    maybeVerify(nb, d);
                    top_results.push({d, nb});
                    if (top_results.size() > ef) {
                        top_results.pop();
                    }
                }
            }
        }
    }
};

}  // namespace sageFlow::join_detail
