#pragma once

#include "operator/join_operator_methods/join_record_blocks.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace sageFlow::join_detail {

// Thread-local generation-stamped visited bitset: O(1) reset, zero heap churn per query.
struct VisitedTable {
    std::vector<uint32_t> stamps;
    uint32_t generation = 1;

    void prepare(size_t n) {
        if (stamps.size() < n) {
            stamps.resize(std::max(n, stamps.size() * 2 + 256), 0);
        }
        ++generation;
        if (generation == 0) {
            std::fill(stamps.begin(), stamps.end(), 0);
            generation = 1;
        }
    }

    bool visit(uint32_t id) {
        if (id >= stamps.size()) {
            stamps.resize(std::max<size_t>(id + 1, stamps.size() * 2 + 256), 0);
        }
        if (stamps[id] == generation) {
            return false;
        }
        stamps[id] = generation;
        return true;
    }
};

inline VisitedTable& threadVisitedTable() {
    thread_local VisitedTable table;
    return table;
}

// Fine-grained concurrent mutable HNSW supporting threshold-aware range join,
// atomic watermark tombstone expiration, and lock-free linearizable sequence visibility.
// Concurrency protocol:
//  - Chunked stable node arena: node pointers never move or invalidate.
//  - At most ONE node.link_mutex is held at a time -> deadlock-free.
//  - Node immutable fields (record, vec, dim, level) are initialized before node
//    publication; published_seq is published via release/acquire after linking.
class ConcurrentRangeHNSW {
public:
    static constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();
    static constexpr uint64_t kPendingSeq = std::numeric_limits<uint64_t>::max();
    static constexpr size_t kChunkBits = 10;
    static constexpr size_t kChunkSize = 1U << kChunkBits;
    static constexpr size_t kChunkMask = kChunkSize - 1;
    static constexpr size_t kMaxChunks = 4096;  // Up to 4,194,304 nodes per side
    static constexpr uint32_t kLinearFallbackCutoff = 64;

    struct Node {
        Record record;
        const float* vec = nullptr;
        int dim = 0;
        int level = 0;
        std::atomic<uint64_t> published_seq{kPendingSeq};
        std::atomic<bool> deleted{false};
        mutable std::shared_mutex link_mutex;
        std::vector<uint32_t> links0;
        std::vector<std::vector<uint32_t>> upper_links;
    };

    struct NodeChunk {
        std::array<Node, kChunkSize> nodes;
    };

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

    ConcurrentRangeHNSW(int m, int ef_construction, int ef_search)
        : m_(std::max(2, m)),
          m_max_(std::max(2, m)),
          m_max0_(std::max(4, m * 2)),
          ef_construction_(std::max(8, ef_construction)),
          ef_search_(std::max(8, ef_search)),
          level_mult_(1.0 / std::log(static_cast<double>(std::max(2, m)))) {
        for (auto& chunk : chunks_) {
            chunk.store(nullptr, std::memory_order_relaxed);
        }
    }

    ~ConcurrentRangeHNSW() {
        for (auto& chunk : chunks_) {
            delete chunk.exchange(nullptr, std::memory_order_acq_rel);
        }
    }

    ConcurrentRangeHNSW(const ConcurrentRangeHNSW&) = delete;
    ConcurrentRangeHNSW& operator=(const ConcurrentRangeHNSW&) = delete;

    // Inserts record, links it into the HNSW graph, then atomically claims and
    // publishes its sequence number so any reader with a higher sequence is guaranteed
    // to find it already reachable in the graph.
    uint64_t insertAndAssignSequence(const Record& record, std::atomic<uint64_t>& next_sequence) {
        const int level = sampleLevel(record->uid_);
        const uint32_t id = allocateNode(record, level);
        linkNode(id, level);
        const uint64_t seq = next_sequence.fetch_add(1, std::memory_order_seq_cst);
        nodeAt(id).published_seq.store(seq, std::memory_order_release);
        return seq;
    }

    // Threshold-aware range search over live (non-deleted) nodes with
    // sequence in [min_seq, probe.sequence) and timestamp in [probe.lo, probe.hi].
    void rangeSearch(Probe& probe, uint64_t min_seq = 0) const {
        const uint32_t total = node_count_.load(std::memory_order_acquire);
        if (total == 0) {
            return;
        }
        if (total <= kLinearFallbackCutoff) {
            for (uint32_t id = 0; id < total; ++id) {
                const auto& node = nodeAt(id);
                if (node.deleted.load(std::memory_order_acquire)) {
                    continue;
                }
                const uint64_t seq = waitSequence(node);
                if (seq >= min_seq && seq < probe.sequence) {
                    probe.verify(Entry{node.record, seq});
                }
            }
            return;
        }

        uint32_t curr_obj = kInvalidId;
        int cur_max_level = -1;
        {
            const auto wait = NativeJoinBreakdown::level > 1 ? NativeJoinBreakdown::now() : 0;
            std::shared_lock ep_lock(entry_mutex_);
            if (NativeJoinBreakdown::level > 1) {
                NativeJoinBreakdown::record(NativeJoinBreakdown::SharedReadAcquire,
                                            NativeJoinBreakdown::now() - wait);
            }
            curr_obj = entry_point_;
            cur_max_level = max_level_;
        }
        if (curr_obj == kInvalidId) {
            return;
        }

        const bool fast_f32 = (probe.record.data_.type_ == DataType::Float32 && probe.record.data_.dim_ > 0);
        const float* qvec = fast_f32 ? reinterpret_cast<const float*>(probe.record.data_.data_.get()) : nullptr;
        const int qdim = probe.record.data_.dim_;
        ComputeEngine fallback_engine;

        auto distTo = [&](uint32_t id) -> float {
            const auto& n = nodeAt(id);
            if (fast_f32 && n.vec && n.dim == qdim) {
                return squaredL2F32Fast(qvec, n.vec, qdim);
            }
            const double d = fallback_engine.EuclideanDistance(probe.record.data_, n.record->data_);
            return static_cast<float>(d * d);
        };

        float curr_dist = distTo(curr_obj);
        std::vector<uint32_t> scratch;
        scratch.reserve(static_cast<size_t>(m_max0_) + 4);

        // Phase 1: Greedy descent on upper layers [cur_max_level .. 1]
        for (int lc = cur_max_level; lc >= 1; --lc) {
            bool changed = true;
            while (changed) {
                changed = false;
                copyNeighbors(curr_obj, lc, scratch);
                for (uint32_t nb : scratch) {
                    const float d = distTo(nb);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        // Phase 2: Threshold-aware layer-0 search
        const float radius_sq_margin = std::isfinite(probe.reject_above)
            ? static_cast<float>(probe.reject_above * 1.005 + 1e-4)
            : std::numeric_limits<float>::infinity();

        auto& visited = threadVisitedTable();
        visited.prepare(total);
        visited.visit(curr_obj);

        std::priority_queue<DistId, std::vector<DistId>, MinDistCmp> candidates;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistCmp> top_results;

        candidates.push({curr_dist, curr_obj});
        auto maybeVerify = [&](uint32_t id, float d2) {
            const auto& node = nodeAt(id);
            if (node.deleted.load(std::memory_order_acquire)) {
                return false;
            }
            const uint64_t seq = waitSequence(node);
            if (seq >= min_seq && seq < probe.sequence) {
                const auto ts = node.record->timestamp_;
                if (ts >= probe.lo && ts <= probe.hi && d2 <= radius_sq_margin) {
                    probe.verify(Entry{node.record, seq});
                }
            }
            // Return true for all non-deleted nodes so ef_search bounds graph traversal
            // even when min_seq > 0 (Local=HNSW after Global sealing).
            return true;
        };

        const bool ep_live = maybeVerify(curr_obj, curr_dist);
        if (ep_live || top_results.empty()) {
            top_results.push({curr_dist, curr_obj});
        }
        const size_t ef = static_cast<size_t>(ef_search_);

        while (!candidates.empty()) {
            const DistId cur = candidates.top();
            const float lower_bound = top_results.size() >= ef
                ? std::max(top_results.top().dist, radius_sq_margin)
                : std::numeric_limits<float>::infinity();
            if (cur.dist > lower_bound) {
                break;
            }
            candidates.pop();

            copyNeighbors(cur.id, 0, scratch);
            for (uint32_t nb : scratch) {
                if (!visited.visit(nb)) {
                    continue;
                }
                const float d = distTo(nb);
                const float bound = top_results.size() >= ef
                    ? std::max(top_results.top().dist, radius_sq_margin)
                    : std::numeric_limits<float>::infinity();
                if (d <= bound) {
                    candidates.push({d, nb});
                    const bool live = maybeVerify(nb, d);
                    if (live) {
                        top_results.push({d, nb});
                        if (top_results.size() > ef) {
                            top_results.pop();
                        }
                    }
                }
            }
        }
    }

    // Collects all non-deleted records with sequence in [first_seq, cut_seq) and timestamp >= lo.
    void collectRange(uint64_t first_seq, uint64_t cut_seq, int64_t lo, std::vector<Entry>& out) const {
        const uint32_t total = node_count_.load(std::memory_order_acquire);
        for (uint32_t id = 0; id < total; ++id) {
            const auto& node = nodeAt(id);
            if (node.deleted.load(std::memory_order_acquire)) {
                continue;
            }
            const uint64_t seq = waitSequence(node);
            if (seq >= first_seq && seq < cut_seq && node.record->timestamp_ >= lo) {
                out.push_back(Entry{node.record, seq});
            }
        }
    }

    // Marks nodes with timestamp < lo as logically deleted tombstones.
    size_t expire(int64_t lo) {
        const uint32_t total = node_count_.load(std::memory_order_acquire);
        size_t removed = 0;
        for (uint32_t id = 0; id < total; ++id) {
            auto& node = nodeAt(id);
            if (!node.deleted.load(std::memory_order_relaxed) && node.record->timestamp_ < lo) {
                bool expected = false;
                if (node.deleted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                    ++removed;
                }
            }
        }
        if (removed) {
            deleted_count_.fetch_add(removed, std::memory_order_relaxed);
        }
        return removed;
    }

    uint32_t totalNodes() const { return node_count_.load(std::memory_order_acquire); }
    size_t deletedNodes() const { return deleted_count_.load(std::memory_order_relaxed); }

private:
    Node& nodeAt(uint32_t id) {
        return chunks_[id >> kChunkBits].load(std::memory_order_acquire)->nodes[id & kChunkMask];
    }

    const Node& nodeAt(uint32_t id) const {
        return chunks_[id >> kChunkBits].load(std::memory_order_acquire)->nodes[id & kChunkMask];
    }

    static uint64_t waitSequence(const Node& node) {
        uint64_t seq = node.published_seq.load(std::memory_order_acquire);
        while (seq == kPendingSeq) {
            std::this_thread::yield();
            seq = node.published_seq.load(std::memory_order_acquire);
        }
        return seq;
    }

    int sampleLevel(uint64_t seed) const {
        uint64_t x = seed * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        const double u = std::max(1e-12, static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0));
        return std::min(16, static_cast<int>(-std::log(u) * level_mult_));
    }

    uint32_t allocateNode(const Record& record, int level) {
        const auto wait = NativeJoinBreakdown::level > 1 ? NativeJoinBreakdown::now() : 0;
        std::lock_guard lock(alloc_mutex_);
        if (NativeJoinBreakdown::level > 1) {
            NativeJoinBreakdown::record(NativeJoinBreakdown::SharedWriteAcquire,
                                        NativeJoinBreakdown::now() - wait);
        }
        const uint32_t id = node_count_.load(std::memory_order_relaxed);
        const size_t chunk_idx = id >> kChunkBits;
        if (chunk_idx >= kMaxChunks) {
            throw std::runtime_error("ConcurrentRangeHNSW node arena capacity exceeded");
        }
        NodeChunk* chunk = chunks_[chunk_idx].load(std::memory_order_relaxed);
        if (!chunk) {
            chunk = new NodeChunk();
            chunks_[chunk_idx].store(chunk, std::memory_order_release);
        }
        Node& node = chunk->nodes[id & kChunkMask];
        node.record = record;
        if (record->data_.type_ == DataType::Float32 && record->data_.dim_ > 0) {
            node.vec = reinterpret_cast<const float*>(record->data_.data_.get());
            node.dim = record->data_.dim_;
        } else {
            node.vec = nullptr;
            node.dim = record->data_.dim_;
        }
        node.level = level;
        node.published_seq.store(kPendingSeq, std::memory_order_relaxed);
        node.deleted.store(false, std::memory_order_relaxed);
        node.links0.reserve(static_cast<size_t>(m_max0_) + 1);
        if (level > 0) {
            node.upper_links.resize(static_cast<size_t>(level));
            for (auto& lv : node.upper_links) {
                lv.reserve(static_cast<size_t>(m_max_) + 1);
            }
        }
        node_count_.store(id + 1, std::memory_order_release);
        return id;
    }

    void copyNeighbors(uint32_t id, int level, std::vector<uint32_t>& out) const {
        const auto& node = nodeAt(id);
        std::shared_lock lock(node.link_mutex);
        if (level == 0) {
            out.assign(node.links0.begin(), node.links0.end());
        } else if (level <= node.level) {
            const auto& vec = node.upper_links[static_cast<size_t>(level - 1)];
            out.assign(vec.begin(), vec.end());
        } else {
            out.clear();
        }
    }

    float pairDist(uint32_t a, uint32_t b, ComputeEngine& engine) const {
        const auto& na = nodeAt(a);
        const auto& nb = nodeAt(b);
        if (na.vec && nb.vec && na.dim == nb.dim) {
            return squaredL2F32Fast(na.vec, nb.vec, na.dim);
        }
        const double d = engine.EuclideanDistance(na.record->data_, nb.record->data_);
        return static_cast<float>(d * d);
    }

    static uint32_t tieHash(uint32_t a, uint32_t b) {
        uint32_t x = (a * 2654435761U) ^ (b * 2246822519U);
        x ^= x >> 16;
        return x;
    }

    void selectNeighborsHeuristic(std::vector<DistId>& candidates, size_t max_m,
                                  std::vector<uint32_t>& selected, ComputeEngine& engine,
                                  uint32_t anchor = kInvalidId, uint32_t preferred = kInvalidId) const {
        selected.clear();
        if (candidates.size() <= max_m) {
            selected.reserve(candidates.size());
            for (const auto& c : candidates) {
                selected.push_back(c.id);
            }
            return;
        }
        std::sort(candidates.begin(), candidates.end(),
                  [anchor, preferred](const DistId& a, const DistId& b) {
                      if (a.dist != b.dist) return a.dist < b.dist;
                      if (a.id == preferred) return true;
                      if (b.id == preferred) return false;
                      return tieHash(anchor, a.id) < tieHash(anchor, b.id);
                  });
        std::vector<DistId> discarded;
        discarded.reserve(candidates.size());
        selected.reserve(max_m);
        for (const auto& c : candidates) {
            if (selected.size() >= max_m) {
                break;
            }
            bool good = true;
            for (uint32_t existing : selected) {
                const float d_ex = pairDist(c.id, existing, engine);
                if (d_ex < c.dist || (c.dist == 0.0f && d_ex == 0.0f)) {
                    good = false;
                    break;
                }
            }
            if (good) {
                selected.push_back(c.id);
            } else {
                discarded.push_back(c);
            }
        }
        for (const auto& c : discarded) {
            if (selected.size() >= max_m) {
                break;
            }
            selected.push_back(c.id);
        }
    }

    void searchLayerForInsert(uint32_t query_id, uint32_t ep, size_t ef, int level,
                              std::vector<DistId>& results, ComputeEngine& engine) const {
        results.clear();
        const uint32_t total = node_count_.load(std::memory_order_acquire);
        auto& visited = threadVisitedTable();
        visited.prepare(total);
        visited.visit(ep);

        const float ep_dist = pairDist(query_id, ep, engine);
        std::priority_queue<DistId, std::vector<DistId>, MinDistCmp> candidates;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistCmp> top;
        candidates.push({ep_dist, ep});
        top.push({ep_dist, ep});

        std::vector<uint32_t> scratch;
        scratch.reserve(static_cast<size_t>(m_max0_) + 4);

        while (!candidates.empty()) {
            const DistId cur = candidates.top();
            if (cur.dist > top.top().dist && top.size() >= ef) {
                break;
            }
            candidates.pop();
            copyNeighbors(cur.id, level, scratch);
            for (uint32_t nb : scratch) {
                if (!visited.visit(nb)) {
                    continue;
                }
                const float d = pairDist(query_id, nb, engine);
                if (top.size() < ef || d < top.top().dist) {
                    candidates.push({d, nb});
                    top.push({d, nb});
                    if (top.size() > ef) {
                        top.pop();
                    }
                }
            }
        }
        results.reserve(top.size());
        while (!top.empty()) {
            results.push_back(top.top());
            top.pop();
        }
    }

    void linkNode(uint32_t id, int level) {
        uint32_t curr_obj = kInvalidId;
        int cur_max_level = -1;
        {
            std::shared_lock ep_lock(entry_mutex_);
            curr_obj = entry_point_;
            cur_max_level = max_level_;
        }
        if (curr_obj == kInvalidId) {
            std::unique_lock ep_lock(entry_mutex_);
            if (entry_point_ == kInvalidId) {
                entry_point_ = id;
                max_level_ = level;
                return;
            }
            curr_obj = entry_point_;
            cur_max_level = max_level_;
        }

        ComputeEngine engine;
        float curr_dist = pairDist(id, curr_obj, engine);
        std::vector<uint32_t> scratch;
        scratch.reserve(static_cast<size_t>(m_max0_) + 4);

        for (int lc = cur_max_level; lc > level; --lc) {
            bool changed = true;
            while (changed) {
                changed = false;
                copyNeighbors(curr_obj, lc, scratch);
                for (uint32_t nb : scratch) {
                    const float d = pairDist(id, nb, engine);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        std::vector<DistId> layer_cands;
        std::vector<uint32_t> selected;
        std::vector<DistId> prune_cands;
        std::vector<uint32_t> pruned;

        const int top_connect_level = std::min(level, cur_max_level);
        for (int lc = top_connect_level; lc >= 0; --lc) {
            const size_t max_m = static_cast<size_t>(lc == 0 ? m_max0_ : m_max_);
            searchLayerForInsert(id, curr_obj, static_cast<size_t>(ef_construction_), lc, layer_cands, engine);

            for (const auto& c : layer_cands) {
                if (c.dist < curr_dist) {
                    curr_dist = c.dist;
                    curr_obj = c.id;
                }
            }

            selectNeighborsHeuristic(layer_cands, static_cast<size_t>(lc == 0 ? m_max0_ : m_), selected, engine, id);

            {
                auto& self = nodeAt(id);
                std::unique_lock lock(self.link_mutex);
                auto& dst = (lc == 0) ? self.links0 : self.upper_links[static_cast<size_t>(lc - 1)];
                dst = selected;
            }

            for (uint32_t nb : selected) {
                auto& neighbor = nodeAt(nb);
                std::unique_lock lock(neighbor.link_mutex);
                if (lc > neighbor.level) {
                    continue;
                }
                auto& nlinks = (lc == 0) ? neighbor.links0 : neighbor.upper_links[static_cast<size_t>(lc - 1)];
                if (std::find(nlinks.begin(), nlinks.end(), id) != nlinks.end()) {
                    continue;
                }
                if (nlinks.size() < max_m) {
                    nlinks.push_back(id);
                } else {
                    prune_cands.clear();
                    prune_cands.reserve(nlinks.size() + 1);
                    // Put newly inserted node first so tied-distance clusters never starve newcomers to in-degree 0
                    prune_cands.push_back({pairDist(nb, id, engine), id});
                    for (uint32_t other : nlinks) {
                        prune_cands.push_back({pairDist(nb, other, engine), other});
                    }
                    selectNeighborsHeuristic(prune_cands, max_m, pruned, engine, nb, id);
                    nlinks.swap(pruned);
                }
            }
        }

        if (level > cur_max_level) {
            std::unique_lock ep_lock(entry_mutex_);
            if (level > max_level_) {
                entry_point_ = id;
                max_level_ = level;
            }
        }
    }

    const int m_;
    const int m_max_;
    const int m_max0_;
    const int ef_construction_;
    const int ef_search_;
    const double level_mult_;

    std::array<std::atomic<NodeChunk*>, kMaxChunks> chunks_{};
    std::atomic<uint32_t> node_count_{0};
    std::atomic<size_t> deleted_count_{0};
    std::mutex alloc_mutex_;

    mutable std::shared_mutex entry_mutex_;
    uint32_t entry_point_ = kInvalidId;
    int max_level_ = -1;
};

// Thread-safe online IVF index for VSJoin Local hot write-tail ablation
// (vsjoin_local_index_type = IVF). Mirrors SharedJoinWindow's lock-released BlockView
// snapshot pattern while using fast NEON centroid assignment.
class OnlineLocalIVF {
public:
    using Centroids = std::vector<Record>;

    OnlineLocalIVF(size_t nlist, size_t nprobes)
        : nlist_(std::max<size_t>(1, nlist)),
          nprobes_(std::clamp<size_t>(nprobes, 1, std::max<size_t>(1, nlist))) {}

    uint64_t insertAndAssignSequence(const Record& record, std::atomic<uint64_t>& next_sequence,
                                     const std::atomic<int64_t>& side_watermark) {
        for (;;) {
            auto choice = nearestCenters(*record, 1);
            std::lock_guard lock(mutex_);
            if (choice.centers != centers_) {
                continue;
            }
            if (record->timestamp_ < side_watermark.load()) {
                throw std::invalid_argument("VSJoin input is older than its completed watermark");
            }
            const size_t list_id = choice.lists.empty() ? 0 : choice.lists.front();
            auto& block = writableBlock(lists_[list_id]);
            const uint64_t seq = next_sequence.fetch_add(1);
            appendEntry(block, {record, seq});
            ++admissions_;
            trainIfReadyLocked();
            return seq;
        }
    }

    void query(Probe& probe, uint64_t cut) {
        std::vector<BlockView> view;
        {
            NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::StateSnapshot);
            for (;;) {
                auto choice = nearestCenters(probe.record, nprobes_);
                std::lock_guard lock(mutex_);
                if (choice.centers != centers_) {
                    continue;
                }
                for (size_t id : choice.lists) {
                    captureBlocks(lists_[id], cut, probe.lo, probe.hi, view);
                }
                break;
            }
        }
        probe.scan(view, cut);
    }

    void snapshot(uint64_t first, uint64_t cut, int64_t lo, std::vector<Entry>& out) const {
        std::vector<BlockView> view;
        {
            std::lock_guard lock(mutex_);
            for (const auto& list : lists_) {
                captureBlocks(list, first, lo, kMaxTime, view);
            }
        }
        for (const auto& bv : view) {
            for (size_t i = 0; i < bv.size; ++i) {
                const auto& item = bv.block->entries[i];
                if (item.sequence >= first && item.sequence < cut && item.record->timestamp_ >= lo) {
                    out.push_back(item);
                }
            }
        }
    }

    size_t expire(int64_t lo) {
        std::lock_guard lock(mutex_);
        size_t removed = 0;
        for (auto& list : lists_) {
            removed += expireBlocks(list, lo);
        }
        return removed;
    }

private:
    struct Choice {
        std::shared_ptr<const Centroids> centers;
        std::vector<size_t> lists;
    };

    static double centroidDistSq(const VectorData& a, const VectorData& b, ComputeEngine& engine) {
        if (a.type_ == DataType::Float32 && b.type_ == DataType::Float32 && a.dim_ == b.dim_ && a.dim_ > 0) {
            return static_cast<double>(squaredL2F32Fast(
                reinterpret_cast<const float*>(a.data_.get()),
                reinterpret_cast<const float*>(b.data_.get()),
                a.dim_));
        }
        const double d = engine.EuclideanDistance(a, b);
        return std::isnan(d) ? std::numeric_limits<double>::infinity() : d * d;
    }

    Choice nearestCenters(const VectorRecord& record, size_t limit) const {
        std::shared_ptr<const Centroids> centers;
        {
            std::lock_guard lock(mutex_);
            centers = centers_;
        }
        if (!centers) {
            return {std::move(centers), {0}};
        }
        std::vector<size_t> ids(centers->size());
        std::iota(ids.begin(), ids.end(), 0);
        if (limit < ids.size()) {
            ComputeEngine engine;
            std::vector<double> dists;
            dists.reserve(ids.size());
            for (const auto& c : *centers) {
                dists.push_back(centroidDistSq(c->data_, record.data_, engine));
            }
            std::partial_sort(ids.begin(), ids.begin() + limit, ids.end(), [&](size_t a, size_t b) {
                return std::pair(dists[a], a) < std::pair(dists[b], b);
            });
            ids.resize(limit);
        }
        return {std::move(centers), std::move(ids)};
    }

    void trainIfReadyLocked() {
        if (centers_ || nlist_ <= 1 || admissions_ < nlist_ * 2) {
            return;
        }
        std::vector<Entry> sample;
        for (const auto& block : lists_.front()) {
            for (size_t i = 0; i < block->size; ++i) {
                sample.push_back(block->entries[i]);
            }
        }
        if (sample.size() < nlist_ * 2) {
            return;
        }
        auto centers = std::make_shared<Centroids>();
        centers->reserve(nlist_);
        for (size_t i = 0; i < nlist_; ++i) {
            centers->push_back(sample[i * sample.size() / nlist_].record);
        }
        ComputeEngine engine;
        std::vector<BlockList> trained(nlist_);
        for (const auto& entry : sample) {
            size_t best = 0;
            double best_d = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < centers->size(); ++i) {
                const double d = centroidDistSq((*centers)[i]->data_, entry.record->data_, engine);
                if (d < best_d) {
                    best_d = d;
                    best = i;
                }
            }
            appendEntry(writableBlock(trained[best]), entry);
        }
        lists_ = std::move(trained);
        centers_ = std::move(centers);
    }

    const size_t nlist_;
    const size_t nprobes_;
    mutable std::mutex mutex_;
    std::shared_ptr<const Centroids> centers_;
    std::vector<BlockList> lists_{1};
    size_t admissions_ = 0;
};

}  // namespace sageFlow::join_detail
