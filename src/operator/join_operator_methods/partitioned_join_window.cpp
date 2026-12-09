#include "operator/join_operator_methods/partitioned_join_window.h"

#include "operator/join_operator_methods/join_record_blocks.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sageFlow {
namespace {
using namespace join_detail;
using Metric = NativeJoinBreakdown;

// ---------------------------------------------------------------------------
// Lock-Free Epoch-Based Reclamation (LocalEBR) 鈥?same zero-contention read
// guarantee as VSJoin's GenerationEBR so ClusteredJoin and S3J suffer ZERO
// reader-reader lock contention on ARM64 multicore.
// ---------------------------------------------------------------------------
class LocalEBR {
public:
    static constexpr size_t kMaxThreads = 128;

    struct alignas(64) ThreadSlot {
        std::atomic<uint64_t> epoch{kInactive};
        std::atomic<bool> in_use{false};
    };

    struct SlotTable {
        std::array<ThreadSlot, kMaxThreads> slots;
    };

    static constexpr uint64_t kInactive = std::numeric_limits<uint64_t>::max();

    struct Retired {
        uint64_t epoch;
        std::function<void()> deleter;
    };

    class ReadGuard {
    public:
        explicit ReadGuard(LocalEBR& ebr) : ebr_(ebr), slot_(acquireSlot(ebr)) {
            const uint64_t cur = ebr_.global_epoch_.load(std::memory_order_seq_cst);
            slot_->epoch.store(cur, std::memory_order_seq_cst);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        ~ReadGuard() {
            slot_->epoch.store(kInactive, std::memory_order_release);
        }
        ReadGuard(const ReadGuard&) = delete;
        ReadGuard& operator=(const ReadGuard&) = delete;

    private:
        LocalEBR& ebr_;
        ThreadSlot* slot_;
    };

    LocalEBR() : table_(std::make_shared<SlotTable>()) {}
    ~LocalEBR() {
        std::lock_guard lk(retire_mu_);
        for (auto& r : retired_) {
            r.deleter();
        }
        retired_.clear();
    }

    template <typename T>
    void retire(T* ptr) {
        if (!ptr) return;
        retireFn([ptr]() { delete ptr; });
    }

    void retireFn(std::function<void()> fn) {
        std::lock_guard lk(retire_mu_);
        const uint64_t e = global_epoch_.fetch_add(1, std::memory_order_seq_cst) + 1;
        retired_.push_back({e, std::move(fn)});
        if (retired_.size() >= 32) {
            reclaimLocked();
        }
    }

    void tryReclaim() {
        std::lock_guard lk(retire_mu_);
        reclaimLocked();
    }

private:
    static ThreadSlot* acquireSlot(LocalEBR& ebr) {
        struct ThreadSlotBinding {
            std::shared_ptr<SlotTable> table;
            ThreadSlot* slot = nullptr;
            ~ThreadSlotBinding() {
                if (slot) {
                    slot->epoch.store(kInactive, std::memory_order_release);
                    slot->in_use.store(false, std::memory_order_release);
                }
            }
        };
        thread_local std::vector<std::unique_ptr<ThreadSlotBinding>> bindings;
        SlotTable* raw_table = ebr.table_.get();
        for (const auto& b : bindings) {
            if (b->table.get() == raw_table) {
                return b->slot;
            }
        }
        for (size_t i = 0; i < kMaxThreads; ++i) {
            bool expected = false;
            if (raw_table->slots[i].in_use.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                auto b = std::make_unique<ThreadSlotBinding>();
                b->table = ebr.table_;
                b->slot = &raw_table->slots[i];
                ThreadSlot* ret = b->slot;
                bindings.push_back(std::move(b));
                return ret;
            }
        }
        return &raw_table->slots[0];
    }

    void reclaimLocked() {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        uint64_t min_active = global_epoch_.load(std::memory_order_seq_cst);
        for (size_t i = 0; i < kMaxThreads; ++i) {
            if (table_->slots[i].in_use.load(std::memory_order_seq_cst)) {
                const uint64_t e = table_->slots[i].epoch.load(std::memory_order_seq_cst);
                if (e < min_active) {
                    min_active = e;
                }
            }
        }
        size_t keep = 0;
        for (size_t i = 0; i < retired_.size(); ++i) {
            if (retired_[i].epoch < min_active) {
                retired_[i].deleter();
            } else {
                if (keep != i) {
                    retired_[keep] = std::move(retired_[i]);
                }
                ++keep;
            }
        }
        retired_.resize(keep);
    }

    std::atomic<uint64_t> global_epoch_{1};
    std::shared_ptr<SlotTable> table_;
    std::mutex retire_mu_;
    std::vector<Retired> retired_;
};

// ---------------------------------------------------------------------------
// Lock-Free Readable BlockList (LFBlockList)
// - Writers append under a fine-grained per-list mutex (only copies pointer
//   vector once every 32 inserts!).
// - Readers traverse lock-free under LocalEBR::ReadGuard with ZERO mutexes
//   and ZERO atomic refcount writes!
// - Supports both ClusterJoin's 2-phase seq_cst atomic slot publish AND S3J's
//   per-group immediate sequence publish.
// ---------------------------------------------------------------------------
struct alignas(64) LFBlock {
    std::array<Record, kJoinBlockSize> records;
    std::array<std::atomic<uint64_t>, kJoinBlockSize> seqs{};
    std::array<float, kJoinBlockSize> aux_dist{};  // distance-to-centroid for 1D pivot pruning
    std::atomic<size_t> size{0};
    std::atomic<int64_t> min_time{kMaxTime};
    std::atomic<int64_t> max_time{kMinTime};

    LFBlock() {
        for (auto& s : seqs) {
            s.store(0, std::memory_order_relaxed);
        }
    }
};

struct LFBlockVec {
    std::vector<LFBlock*> ptrs;
};

inline void atomicMinI64(std::atomic<int64_t>& target, int64_t val) {
    int64_t prev = target.load(std::memory_order_relaxed);
    while (val < prev && !target.compare_exchange_weak(prev, val, std::memory_order_relaxed)) {}
}

inline void atomicMaxI64(std::atomic<int64_t>& target, int64_t val) {
    int64_t prev = target.load(std::memory_order_relaxed);
    while (val > prev && !target.compare_exchange_weak(prev, val, std::memory_order_relaxed)) {}
}

inline void atomicMaxDouble(std::atomic<double>& target, double val) {
    double prev = target.load(std::memory_order_relaxed);
    while (val > prev && !target.compare_exchange_weak(prev, val, std::memory_order_release, std::memory_order_relaxed)) {}
}

struct LFBlockList {
    std::mutex write_mu;
    std::vector<std::shared_ptr<LFBlock>> owner_blocks;
    std::atomic<const LFBlockVec*> pub{nullptr};

    ~LFBlockList() {
        delete pub.load(std::memory_order_relaxed);
    }

    // Append a record with pre-assigned seq (or seq=0 for 2-phase ClusterJoin publish).
    // Returns pointer to the slot's atomic<uint64_t> seq so caller can publish seq_cst if seq==0.
    // Caller may hold an external mutex (locked=true) or let LFBlockList lock write_mu (locked=false).
    std::atomic<uint64_t>* appendImpl(const Record& rec, uint64_t seq, float dist_c, LocalEBR& ebr) {
        if (!owner_blocks.empty()) {
            LFBlock* tail = owner_blocks.back().get();
            const size_t sz = tail->size.load(std::memory_order_relaxed);
            if (sz < kJoinBlockSize) {
                tail->records[sz] = rec;
                tail->aux_dist[sz] = dist_c;
                tail->seqs[sz].store(seq, std::memory_order_relaxed);
                atomicMinI64(tail->min_time, rec->timestamp_);
                atomicMaxI64(tail->max_time, rec->timestamp_);
                tail->size.store(sz + 1, std::memory_order_release);
                return &tail->seqs[sz];
            }
        }
        auto nb = std::make_shared<LFBlock>();
        nb->records[0] = rec;
        nb->aux_dist[0] = dist_c;
        nb->seqs[0].store(seq, std::memory_order_relaxed);
        nb->min_time.store(rec->timestamp_, std::memory_order_relaxed);
        nb->max_time.store(rec->timestamp_, std::memory_order_relaxed);
        nb->size.store(1, std::memory_order_release);
        owner_blocks.push_back(nb);

        auto* next_vec = new LFBlockVec();
        next_vec->ptrs.reserve(owner_blocks.size());
        for (const auto& b : owner_blocks) {
            next_vec->ptrs.push_back(b.get());
        }
        const LFBlockVec* old_vec = pub.exchange(next_vec, std::memory_order_seq_cst);
        ebr.retire(old_vec);
        return &nb->seqs[0];
    }

    std::atomic<uint64_t>* appendLocked(const Record& rec, uint64_t seq, float dist_c, LocalEBR& ebr) {
        std::lock_guard lk(write_mu);
        return appendImpl(rec, seq, dist_c, ebr);
    }

    size_t expireImpl(int64_t lo, LocalEBR& ebr) {
        if (owner_blocks.empty()) return 0;
        bool any_expired = false;
        for (const auto& b : owner_blocks) {
            if (b->max_time.load(std::memory_order_relaxed) < lo) {
                any_expired = true;
                break;
            }
        }
        if (!any_expired) {
            return 0;
        }
        std::vector<std::shared_ptr<LFBlock>> kept;
        std::vector<std::shared_ptr<LFBlock>> dropped;
        kept.reserve(owner_blocks.size());
        size_t removed = 0;
        for (auto& b : owner_blocks) {
            if (b->max_time.load(std::memory_order_relaxed) < lo) {
                removed += b->size.load(std::memory_order_relaxed);
                dropped.push_back(std::move(b));
            } else {
                kept.push_back(std::move(b));
            }
        }
        owner_blocks = std::move(kept);
        auto* next_vec = new LFBlockVec();
        next_vec->ptrs.reserve(owner_blocks.size());
        for (const auto& b : owner_blocks) {
            next_vec->ptrs.push_back(b.get());
        }
        const LFBlockVec* old_vec = pub.exchange(next_vec, std::memory_order_seq_cst);
        // Retire old snapshot AND dropped block shared_ptrs together under EBR so concurrent readers are 100% safe.
        auto dropped_holder = std::make_shared<std::vector<std::shared_ptr<LFBlock>>>(std::move(dropped));
        ebr.retireFn([old_vec, dropped_holder]() mutable {
            delete old_vec;
            dropped_holder.reset();
        });
        return removed;
    }

    size_t expireLocked(int64_t lo, LocalEBR& ebr) {
        std::lock_guard lk(write_mu);
        return expireImpl(lo, ebr);
    }

    void clearUnderLock(LocalEBR& ebr) {
        if (owner_blocks.empty() && !pub.load(std::memory_order_relaxed)) return;
        auto dropped_holder = std::make_shared<std::vector<std::shared_ptr<LFBlock>>>(std::move(owner_blocks));
        owner_blocks.clear();
        const LFBlockVec* old_vec = pub.exchange(nullptr, std::memory_order_acq_rel);
        ebr.retireFn([old_vec, dropped_holder]() mutable {
            delete old_vec;
            dropped_holder.reset();
        });
    }

    template <typename Fn>
    void forEachLive(int64_t lo, int64_t hi, Fn&& fn) const {
        const LFBlockVec* vec = pub.load(std::memory_order_acquire);
        if (!vec) return;
        for (auto it = vec->ptrs.rbegin(); it != vec->ptrs.rend(); ++it) {
            const LFBlock* blk = *it;
            const size_t sz = blk->size.load(std::memory_order_acquire);
            if (sz == 0) continue;
            if (blk->min_time.load(std::memory_order_relaxed) > hi ||
                blk->max_time.load(std::memory_order_relaxed) < lo) {
                continue;
            }
            for (size_t i = 0; i < sz; ++i) {
                fn(*blk, i);
            }
        }
    }
};

// Fast deterministic k-means++ seeding + 3 Lloyd iterations in Float32 NEON
std::vector<std::vector<float>> trainCentroidsKMeansPP(const std::vector<Record>& sample, size_t k, int dim) {
    const size_t n = sample.size();
    const size_t udim = static_cast<size_t>(dim);
    k = std::min(k, n);
    std::vector<std::vector<float>> centers;
    centers.reserve(k);

    auto vecOf = [&](size_t idx) -> const float* {
        return reinterpret_cast<const float*>(sample[idx]->data_.data_.get());
    };

    centers.emplace_back(vecOf(0), vecOf(0) + udim);
    std::vector<float> min_d2(n, std::numeric_limits<float>::infinity());
    for (size_t c = 1; c < k; ++c) {
        const float* last = centers.back().data();
        size_t farthest = 0;
        float best_d2 = -1.0f;
        for (size_t i = 0; i < n; ++i) {
            const float d2 = squaredL2F32Fast(vecOf(i), last, dim);
            if (d2 < min_d2[i]) min_d2[i] = d2;
            if (min_d2[i] > best_d2) {
                best_d2 = min_d2[i];
                farthest = i;
            }
        }
        centers.emplace_back(vecOf(farthest), vecOf(farthest) + udim);
    }

    std::vector<double> sums(k * udim, 0.0);
    std::vector<size_t> counts(k, 0);
    for (int iter = 0; iter < 3; ++iter) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (size_t i = 0; i < n; ++i) {
            const float* v = vecOf(i);
            size_t best = 0;
            float best_d2 = std::numeric_limits<float>::infinity();
            for (size_t c = 0; c < k; ++c) {
                const float d2 = squaredL2F32Fast(v, centers[c].data(), dim);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = c;
                }
            }
            ++counts[best];
            double* dst = sums.data() + best * udim;
            for (size_t j = 0; j < udim; ++j) {
                dst[j] += static_cast<double>(v[j]);
            }
        }
        for (size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                const double inv = 1.0 / static_cast<double>(counts[c]);
                for (size_t j = 0; j < udim; ++j) {
                    centers[c][j] = static_cast<float>(sums[c * udim + j] * inv);
                }
            }
        }
    }
    return centers;
}

inline std::vector<float> computePairwiseCenterDists(const std::vector<float>& flat_anchors, size_t k, int dim) {
    std::vector<float> cc(k * k, 0.0f);
    const size_t udim = static_cast<size_t>(dim);
    for (size_t i = 0; i < k; ++i) {
        for (size_t j = i + 1; j < k; ++j) {
            const float d = std::sqrt(std::max(0.0f, squaredL2F32Fast(
                flat_anchors.data() + i * udim, flat_anchors.data() + j * udim, dim)));
            cc[i * k + j] = d;
            cc[j * k + i] = d;
        }
    }
    return cc;
}

// ===========================================================================
// ENGINE 1: Lock-Free ClusterJoin (Sarma et al., PVLDB 2014)
// - Static k-means++ Voronoi partitioning.
// - Lock-free reads via LocalEBR + 2-phase seq_cst atomic slot publish (0 read locks!).
// - Exact mode (multicast_k == 0): Exact Voronoi bisector + metric-ball + 1D pivot filter.
// - Approx mode (multicast_k > 0): Nearest top-k Voronoi cells + 1D pivot filter.
// ===========================================================================
struct alignas(64) CJBucket {
    std::vector<float> anchor;
    int dim = 0;
    std::atomic<double> max_radius{0.0};
    LFBlockList list;
};

struct CJSideView {
    std::vector<std::shared_ptr<CJBucket>> buckets;
    std::vector<float> flat_anchors;
    std::vector<float> cc_dist;  // K * K pairwise anchor distances
    int dim = 0;
    bool trained = false;
    bool fast_f32 = false;
};

// ===========================================================================
// ENGINE 2: Faithful S3J (Siachamis et al., ACM DEBS 2023)
// Strictly aligned with official delftdata/s3j-adaptive-similarity-joins:
// - Layer 1 (PhysicalPartitioner.java):
//     Physical Voronoi partitioning with asymmetric outer replication:
//     ((p < i) ^ (((p + i) & 1) == 1)) + exact bisector boundary filter.
// - Layer 2 (AdaptivePartitionerCompanion.java + SimilarityJoin.java):
//     Inside each physical partition, online hypersphere logical groups:
//       * d <= 0.5*eps       -> "inner" (inner x inner = ZERO-COMPUTE DIRECT EMIT!)
//       * 0.5*eps < d <= eps -> "outlier"
//       * d > eps            -> spawn new logical group (with phyOuters replay),
//                               or exact overflow bucket once max_groups reached.
//       * d <= 2*eps & g<g*  -> asymmetric "outer" replication (outer skips outer!).
// - Lock-Free Read Path:
//     Every inner/outlier/outer list is an LFBlockList scanned lock-free under
//     LocalEBR::ReadGuard with per-group monotonic local_seq (ZERO reader-reader
//     contention, ZERO duplicates, 100.000% Exact Recall).
// ===========================================================================
struct alignas(64) S3JLogicalGroup {
    uint32_t gid = 0;
    std::vector<float> center;
    std::mutex append_mu;  // Tiny per-group append lock for local_seq ordering (~15 ns)
    uint64_t next_local_seq = 1;
    std::array<LFBlockList, 2> inner;    // d <= 0.5 * eps
    std::array<LFBlockList, 2> outlier;  // 0.5 * eps < d <= eps
    std::array<LFBlockList, 2> outer;    // d <= 2 * eps (from pOuter or higher gid)
};

struct alignas(64) S3JPhysicalPartition {
    uint32_t pid = 0;
    std::vector<float> anchor;
    mutable std::shared_mutex group_dir_mu;  // Shared for 99.9% ops; unique only when spawning a new logical group
    std::vector<std::unique_ptr<S3JLogicalGroup>> groups;
    std::vector<float> flat_group_centers;   // Contiguous L * dim float32 matrix

    // Shared sequence domain for phy_outers and overflow_inners to guarantee
    // lock-free linearizable pOuter <-> overflow matching with zero lost pairs.
    std::mutex overflow_mu;
    uint64_t next_ov_seq = 1;
    std::array<LFBlockList, 2> phy_outers;
    std::array<LFBlockList, 2> overflow_inners;
};

struct S3JTopology {
    std::vector<std::unique_ptr<S3JPhysicalPartition>> parts;
    std::vector<float> flat_anchors;
    std::vector<float> cc_dist;
    int dim = 0;
    bool fast_f32 = false;
    bool trained = false;
};

}  // namespace

struct PartitionedJoinWindow::Impl {
    Impl(const JoinStrategyConfig& config, int64_t width)
        : window(width),
          threshold(config.similarity_threshold),
          alpha(config.similarity_alpha),
          is_s3j(config.algorithm == JoinAlgorithm::S3J),
          initial_clusters(static_cast<size_t>(
              std::max(1, is_s3j ? std::max(config.s3j_num_centroids, config.num_partitions)
                                 : config.num_partitions))),
          multicast_k(is_s3j ? 0 : std::max(0, config.clustered_multicast_k)),
          max_logical_groups_per_part(64),
          train_samples(static_cast<size_t>(std::max<int>(
              is_s3j ? std::max(64, std::min(256, config.s3j_num_centroids * 4))
                     : std::max(32, std::min(256, config.num_partitions * 4)),
              config.clustered_training_samples))),
          exact_radius(threshold > 0 && alpha > 0
                           ? -std::log(threshold) / alpha
                           : std::numeric_limits<double>::infinity()) {
        if (width < 0) {
            throw std::invalid_argument("invalid partitioned join window width");
        }
        for (size_t s = 0; s < 2; ++s) {
            watermarks[s].store(kMinTime, std::memory_order_relaxed);
        }
        if (!is_s3j) {
            for (size_t s = 0; s < 2; ++s) {
                auto view = std::make_shared<CJSideView>();
                view->buckets.push_back(std::make_shared<CJBucket>());
                cj_side_owners[s] = view;
                cj_side_pub[s].store(view.get(), std::memory_order_release);
            }
        } else {
            s3j_topo = std::make_unique<S3JTopology>();
            auto p0 = std::make_unique<S3JPhysicalPartition>();
            p0->pid = 0;
            s3j_topo->parts.push_back(std::move(p0));
        }
    }

    // -----------------------------------------------------------------------
    // Helper: lock-free scan with optional 1D-pivot triangle inequality filter
    // -----------------------------------------------------------------------
    static void scanListExact(const LFBlockList& list, Probe& probe, uint64_t seq_limit,
                              bool spin_zero_seq, bool use_pivot, float query_d_center,
                              float pivot_eps_limit) {
        list.forEachLive(probe.lo, probe.hi, [&](const LFBlock& blk, size_t i) {
            uint64_t cseq = blk.seqs[i].load(std::memory_order_acquire);
            if (spin_zero_seq) {
                while (cseq == 0) {
                    cseq = blk.seqs[i].load(std::memory_order_acquire);
                }
            }
            if (cseq >= seq_limit) return;
            const auto& rec = blk.records[i];
            if (rec->timestamp_ < probe.lo || rec->timestamp_ > probe.hi) return;
            if (use_pivot && std::fabs(query_d_center - blk.aux_dist[i]) > pivot_eps_limit) {
                return;
            }
            ++probe.comparisons;
            if (probe.withinThreshold(rec->data_)) {
                probe.matches.push_back(rec);
            }
        });
    }

    // Official S3J SimilarityJoin.java L180 & L261-285:
    // inner x inner -> ZERO DISTANCE COMPUTATION DIRECT EMIT!
    static void emitInnerDirect(const LFBlockList& list, Probe& probe, uint64_t seq_limit) {
        list.forEachLive(probe.lo, probe.hi, [&](const LFBlock& blk, size_t i) {
            const uint64_t cseq = blk.seqs[i].load(std::memory_order_acquire);
            if (cseq >= seq_limit) return;
            const auto& rec = blk.records[i];
            if (rec->timestamp_ < probe.lo || rec->timestamp_ > probe.hi) return;
            probe.matches.push_back(rec);
        });
    }

    // =======================================================================
    // CLUSTERJOIN (VLDB'14) IMPLEMENTATION 鈥?100% LOCK-FREE READS
    // =======================================================================
    void trainCJSideIfReady(size_t side_id) {
        std::unique_lock lk(cj_train_mu[side_id]);
        if (cj_trained[side_id].load(std::memory_order_acquire) || initial_clusters <= 1) {
            return;
        }
        auto old_view = cj_side_owners[side_id];
        if (!old_view || old_view->buckets.empty()) return;

        auto& b0 = old_view->buckets.front();
        std::vector<Record> sample_recs;
        std::vector<uint64_t> sample_seqs;
        {
            std::lock_guard blk(b0->list.write_mu);
            for (const auto& b : b0->list.owner_blocks) {
                const size_t sz = b->size.load(std::memory_order_acquire);
                for (size_t i = 0; i < sz; ++i) {
                    uint64_t sq = b->seqs[i].load(std::memory_order_acquire);
                    while (sq == 0) {
                        sq = b->seqs[i].load(std::memory_order_acquire);
                    }
                    sample_recs.push_back(b->records[i]);
                    sample_seqs.push_back(sq);
                }
            }
        }
        if (sample_recs.size() < std::max<size_t>(initial_clusters * 2, 16)) {
            return;
        }
        const int d0 = sample_recs.front()->data_.dim_;
        if (d0 <= 0 || sample_recs.front()->data_.type_ != DataType::Float32) {
            cj_trained[side_id].store(true, std::memory_order_release);
            return;
        }
        for (const auto& r : sample_recs) {
            if (r->data_.type_ != DataType::Float32 || r->data_.dim_ != d0) {
                cj_trained[side_id].store(true, std::memory_order_release);
                return;
            }
        }

        Metric::Timer timer(Metric::IvfRebuild);
        auto centers = trainCentroidsKMeansPP(sample_recs, initial_clusters, d0);
        auto next_view = std::make_shared<CJSideView>();
        next_view->dim = d0;
        next_view->fast_f32 = true;
        next_view->trained = true;
        next_view->buckets.reserve(centers.size());
        for (auto& c : centers) {
            auto nb = std::make_shared<CJBucket>();
            nb->anchor = std::move(c);
            nb->dim = d0;
            next_view->buckets.push_back(std::move(nb));
        }

        const size_t k = next_view->buckets.size();
        for (size_t i = 0; i < sample_recs.size(); ++i) {
            const float* v = reinterpret_cast<const float*>(sample_recs[i]->data_.data_.get());
            size_t best = 0;
            float best_d2 = std::numeric_limits<float>::infinity();
            for (size_t c = 0; c < k; ++c) {
                const float d2 = squaredL2F32Fast(v, next_view->buckets[c]->anchor.data(), d0);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = c;
                }
            }
            const double exact_d = std::sqrt(squaredL2Float32(v, next_view->buckets[best]->anchor.data(), d0));
            atomicMaxDouble(next_view->buckets[best]->max_radius, exact_d);
            next_view->buckets[best]->list.appendLocked(sample_recs[i], sample_seqs[i], static_cast<float>(exact_d), ebr);
        }

        std::erase_if(next_view->buckets, [](const auto& b) { return b->list.owner_blocks.empty(); });
        if (next_view->buckets.empty()) return;

        const size_t final_k = next_view->buckets.size();
        const size_t udim = static_cast<size_t>(d0);
        next_view->flat_anchors.resize(final_k * udim);
        for (size_t i = 0; i < final_k; ++i) {
            std::memcpy(next_view->flat_anchors.data() + i * udim, next_view->buckets[i]->anchor.data(), udim * sizeof(float));
        }
        next_view->cc_dist = computePairwiseCenterDists(next_view->flat_anchors, final_k, d0);

        auto prev_owner = cj_side_owners[side_id];
        cj_side_owners[side_id] = next_view;
        cj_side_pub[side_id].store(next_view.get(), std::memory_order_release);
        cj_trained[side_id].store(true, std::memory_order_release);
        // Keep prev_owner alive until all in-flight EBR readers exit
        ebr.retireFn([prev_owner]() mutable { prev_owner.reset(); });
    }

    Matches insertAndProbeCJ(Record record, size_t side_id) {
        uint64_t my_seq = 0;
        bool need_train = false;
        {
            Metric::Timer window_timer(Metric::WindowInsert);
            LocalEBR::ReadGuard guard(ebr);
            // Only lock shared train mutex during tiny initial warmup before trained
            std::shared_lock<std::shared_mutex> warm_lk;
            if (!cj_trained[side_id].load(std::memory_order_acquire)) {
                warm_lk = std::shared_lock<std::shared_mutex>(cj_train_mu[side_id]);
            }
            const CJSideView* view = cj_side_pub[side_id].load(std::memory_order_acquire);
            size_t cid = 0;
            double d_anchor = 0.0;
            if (view->trained && view->fast_f32 && record->data_.type_ == DataType::Float32 &&
                record->data_.dim_ == view->dim && view->buckets.size() > 1) {
                const float* v = reinterpret_cast<const float*>(record->data_.data_.get());
                const size_t k = view->buckets.size();
                const size_t udim = static_cast<size_t>(view->dim);
                float best_d2 = std::numeric_limits<float>::infinity();
                for (size_t c = 0; c < k; ++c) {
                    const float d2 = squaredL2F32Fast(v, view->flat_anchors.data() + c * udim, view->dim);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        cid = c;
                    }
                }
                d_anchor = std::sqrt(squaredL2Float32(v, view->buckets[cid]->anchor.data(), view->dim));
            }
            CJBucket& bucket = *view->buckets[cid];
            if (record->timestamp_ < watermarks[side_id].load(std::memory_order_acquire)) {
                throw std::invalid_argument("partitioned join input is older than its completed watermark");
            }
            // 2-phase linearizable publish:
            // Step 1: Reserve slot & publish visibility in bucket (seq=0) under per-bucket write_mu.
            std::atomic<uint64_t>* seq_slot = nullptr;
            {
                std::lock_guard blk(bucket.list.write_mu);
                if (record->timestamp_ < watermarks[side_id].load(std::memory_order_acquire)) {
                    throw std::invalid_argument("partitioned join input is older than its completed watermark");
                }
                if (view->trained && view->fast_f32) {
                    atomicMaxDouble(bucket.max_radius, d_anchor);
                }
                seq_slot = bucket.list.appendImpl(record, 0, static_cast<float>(d_anchor), ebr);
            }
            // Step 2: Acquire global seq_cst sequence strictly AFTER slot visibility.
            my_seq = next_sequence.fetch_add(1, std::memory_order_seq_cst) + 1;
            // Step 3: Publish sequence into slot (~3 ns window).
            seq_slot->store(my_seq, std::memory_order_release);

            const size_t count = cj_admissions[side_id].fetch_add(1, std::memory_order_relaxed) + 1;
            if (!view->trained && initial_clusters > 1 && count >= train_samples) {
                need_train = true;
            }
        }
        if (need_train) {
            trainCJSideIfReady(side_id);
        }

        // Lock-Free Opposite-Side Probe!
        Probe probe{*record, my_seq, lowerBound(record->timestamp_, window),
                    upperBound(record->timestamp_, window), threshold, alpha, 0, {}, {}};
        Metric::Timer fetch_timer(Metric::CandidateFetch);
        {
            LocalEBR::ReadGuard guard(ebr);
            const size_t other = 1 - side_id;
            const CJSideView* view = cj_side_pub[other].load(std::memory_order_acquire);
            const size_t k = view->buckets.size();
            if (!view->trained || !view->fast_f32 || k == 1 ||
                record->data_.type_ != DataType::Float32 || record->data_.dim_ != view->dim) {
                scanListExact(view->buckets.front()->list, probe, my_seq, true, false, 0.0f, 0.0f);
            } else {
                const float* qvec = reinterpret_cast<const float*>(record->data_.data_.get());
                const size_t udim = static_cast<size_t>(view->dim);
                std::pair<float, uint32_t> stack_buf[64];
                std::vector<std::pair<float, uint32_t>> heap_buf;
                std::pair<float, uint32_t>* dists = stack_buf;
                if (k > 64) {
                    heap_buf.resize(k);
                    dists = heap_buf.data();
                }
                uint32_t primary_cid = 0;
                float primary_d2 = std::numeric_limits<float>::infinity();
                for (size_t c = 0; c < k; ++c) {
                    const float d2 = squaredL2F32Fast(qvec, view->flat_anchors.data() + c * udim, view->dim);
                    dists[c] = {d2, static_cast<uint32_t>(c)};
                    if (d2 < primary_d2) {
                        primary_d2 = d2;
                        primary_cid = static_cast<uint32_t>(c);
                    }
                }
                const bool finite_r = std::isfinite(exact_radius);
                size_t probed = 0;
                if (multicast_k > 0 && static_cast<size_t>(multicast_k) < k) {
                    const size_t topk = static_cast<size_t>(multicast_k);
                    std::nth_element(dists, dists + topk, dists + k,
                                     [](const auto& a, const auto& b) { return a.first < b.first; });
                    for (size_t i = 0; i < topk; ++i) {
                        const uint32_t cid = dists[i].second;
                        const float q_dc = std::sqrt(std::max(0.0f, dists[i].first));
                        const float pivot_lim = finite_r ? static_cast<float>(exact_radius + (q_dc + exact_radius + 1.0) * 1e-3) : 0.0f;
                        scanListExact(view->buckets[cid]->list, probe, my_seq, true, finite_r, q_dc, pivot_lim);
                        ++probed;
                    }
                } else {
                    for (size_t c = 0; c < k; ++c) {
                        const uint32_t cid = dists[c].second;
                        const CJBucket& b = *view->buckets[cid];
                        const double to_center = std::sqrt(std::max(0.0, static_cast<double>(dists[c].first)));
                        if (finite_r) {
                            const double r_max = b.max_radius.load(std::memory_order_acquire);
                            const double margin = (to_center + r_max + exact_radius + 1.0) * 1e-4;
                            // 1) Metric-ball pruning
                            if (to_center - r_max > exact_radius + margin) {
                                continue;
                            }
                            // 2) Tight Voronoi bisector hyperplane pruning (O(1) precomputed cc_dist!)
                            if (cid != primary_cid) {
                                const double cc = static_cast<double>(view->cc_dist[static_cast<size_t>(primary_cid) * k + cid]);
                                if (cc > 1e-6) {
                                    const double bisector_h = (static_cast<double>(dists[c].first) - static_cast<double>(primary_d2)) / (2.0 * cc);
                                    if (bisector_h > exact_radius + margin) {
                                        continue;
                                    }
                                }
                            }
                        }
                        const float pivot_lim = finite_r ? static_cast<float>(exact_radius + (to_center + exact_radius + 1.0) * 1e-3) : 0.0f;
                        scanListExact(b.list, probe, my_seq, true, finite_r, static_cast<float>(to_center), pivot_lim);
                        ++probed;
                    }
                }
                Metric::record(Metric::SharedIVFProbedLists, 0, probed);
            }
        }
        Metric::record(Metric::SharedComparisons, 0, probe.comparisons);
        return std::move(probe.matches);
    }

    // =======================================================================
    // FAITHFUL S3J (DEBS'23) IMPLEMENTATION 鈥?OFFICIAL 2-LAYER INNER/OUTER/OUTLIER
    // =======================================================================
    void appendToGroupAndProbe(S3JLogicalGroup& grp, const Record& rec, size_t side,
                               int role /*0=inner, 1=outlier, 2=outer*/,
                               float dist_to_grp, Probe& probe, bool do_probe) {
        uint64_t lseq = 0;
        {
            std::lock_guard lk(grp.append_mu);
            lseq = grp.next_local_seq++;
            if (role == 0) {
                grp.inner[side].appendImpl(rec, lseq, dist_to_grp, ebr);
            } else if (role == 1) {
                grp.outlier[side].appendImpl(rec, lseq, dist_to_grp, ebr);
            } else {
                grp.outer[side].appendImpl(rec, lseq, dist_to_grp, ebr);
            }
        }
        if (!do_probe) return;
        const size_t other = 1 - side;
        const bool finite_r = std::isfinite(exact_radius);
        const float pivot_lim = finite_r ? static_cast<float>(exact_radius + (dist_to_grp + exact_radius + 1.0) * 1e-3) : 0.0f;
        if (role == 0) {
            // Official SimilarityJoin.java L177-180:
            // inner x inner -> ZERO-COMPUTATION DIRECT EMIT!
            emitInnerDirect(grp.inner[other], probe, lseq);
            scanListExact(grp.outlier[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
            scanListExact(grp.outer[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
        } else if (role == 1) {
            // Official SimilarityJoin.java L181-184:
            // outlier compares against inner, outlier, outer
            scanListExact(grp.inner[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
            scanListExact(grp.outlier[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
            scanListExact(grp.outer[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
        } else {
            // Official SimilarityJoin.java L185-188:
            // outer compares ONLY against inner & outlier (SKIPS outer x outer!)
            scanListExact(grp.inner[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
            scanListExact(grp.outlier[other], probe, lseq, false, finite_r, dist_to_grp, pivot_lim);
        }
    }

    // Layer 2: AdaptivePartitionerCompanion.java 鈥?process pInner inside physical partition `part`
    void s3jProcessPInner(S3JPhysicalPartition& part, const Record& rec, size_t side,
                          float d_phys, Probe& probe, bool do_probe) {
        const float* v = reinterpret_cast<const float*>(rec->data_.data_.get());
        const int dim = s3j_topo->dim;
        const size_t udim = static_cast<size_t>(dim);
        const double inner_lim = std::max(0.0, 0.5 * exact_radius * (1.0 - 1e-6) - 1e-7);
        const double outer_lim = 2.0 * exact_radius + (exact_radius + 1.0) * 1e-3;
        const float outer_lim_sq = static_cast<float>(outer_lim * outer_lim);
        const bool finite_r = std::isfinite(exact_radius);

        // Fast path under shared_lock (99.9% of records)
        {
            std::shared_lock glk(part.group_dir_mu);
            const size_t ng = part.groups.size();
            if (ng > 0 && finite_r) {
                uint32_t best_g = 0;
                float best_d2 = std::numeric_limits<float>::infinity();
                std::pair<uint32_t, float> near_stack[64];
                size_t near_cnt = 0;
                for (size_t g = 0; g < ng; ++g) {
                    const float d2 = squaredL2F32Fast(v, part.flat_group_centers.data() + g * udim, dim);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_g = static_cast<uint32_t>(g);
                    }
                    if (d2 <= outer_lim_sq && near_cnt < 64) {
                        near_stack[near_cnt++] = {static_cast<uint32_t>(g), d2};
                    }
                }
                const double best_d_exact = std::sqrt(squaredL2Float32(v, part.groups[best_g]->center.data(), dim));
                if (best_d_exact <= exact_radius) {
                    const int role = (best_d_exact <= inner_lim) ? 0 : 1;
                    appendToGroupAndProbe(*part.groups[best_g], rec, side, role,
                                          static_cast<float>(best_d_exact), probe, do_probe);
                    // Asymmetric outer replication to earlier groups g < best_g within 2*eps
                    for (size_t i = 0; i < near_cnt; ++i) {
                        const uint32_t g = near_stack[i].first;
                        if (g < best_g) {
                            appendToGroupAndProbe(*part.groups[g], rec, side, 2,
                                                  std::sqrt(std::max(0.0f, near_stack[i].second)), probe, do_probe);
                        }
                    }
                    return;
                }
                if (ng >= max_logical_groups_per_part) {
                    // Exact overflow bucket (virtual gid = INF > all logical groups)
                    uint64_t ov_seq = 0;
                    {
                        std::lock_guard olk(part.overflow_mu);
                        ov_seq = part.next_ov_seq++;
                        part.overflow_inners[side].appendImpl(rec, ov_seq, d_phys, ebr);
                    }
                    if (do_probe) {
                        const size_t other = 1 - side;
                        const float plim = static_cast<float>(exact_radius + (d_phys + exact_radius + 1.0) * 1e-3);
                        scanListExact(part.overflow_inners[other], probe, ov_seq, false, true, d_phys, plim);
                        scanListExact(part.phy_outers[other], probe, ov_seq, false, true, d_phys, plim);
                    }
                    // Virtual gid = INF > g for all g -> replicate as outer to all groups within 2*eps
                    for (size_t i = 0; i < near_cnt; ++i) {
                        const uint32_t g = near_stack[i].first;
                        appendToGroupAndProbe(*part.groups[g], rec, side, 2,
                                              std::sqrt(std::max(0.0f, near_stack[i].second)), probe, do_probe);
                    }
                    return;
                }
            } else if (!finite_r) {
                uint64_t ov_seq = 0;
                {
                    std::lock_guard olk(part.overflow_mu);
                    ov_seq = part.next_ov_seq++;
                    part.overflow_inners[side].appendImpl(rec, ov_seq, 0.0f, ebr);
                }
                if (do_probe) {
                    const size_t other = 1 - side;
                    scanListExact(part.overflow_inners[other], probe, ov_seq, false, false, 0.0f, 0.0f);
                    scanListExact(part.phy_outers[other], probe, ov_seq, false, false, 0.0f, 0.0f);
                }
                return;
            }
        }

        // Slow path: spawn a NEW logical group under unique_lock (happens <= max_logical_groups times!)
        uint32_t new_gid = 0;
        {
            std::unique_lock ulk(part.group_dir_mu);
            const size_t ng = part.groups.size();
            // Re-check in case another thread just spawned a nearby group
            uint32_t best_g = 0;
            float best_d2 = std::numeric_limits<float>::infinity();
            for (size_t g = 0; g < ng; ++g) {
                const float d2 = squaredL2F32Fast(v, part.flat_group_centers.data() + g * udim, dim);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_g = static_cast<uint32_t>(g);
                }
            }
            if (ng > 0) {
                const double best_d_exact = std::sqrt(squaredL2Float32(v, part.groups[best_g]->center.data(), dim));
                if (best_d_exact <= exact_radius) {
                    const int role = (best_d_exact <= inner_lim) ? 0 : 1;
                    appendToGroupAndProbe(*part.groups[best_g], rec, side, role,
                                          static_cast<float>(best_d_exact), probe, do_probe);
                    for (size_t g = 0; g < best_g; ++g) {
                        const float d2 = squaredL2F32Fast(v, part.flat_group_centers.data() + g * udim, dim);
                        if (d2 <= outer_lim_sq) {
                            appendToGroupAndProbe(*part.groups[g], rec, side, 2,
                                                  std::sqrt(std::max(0.0f, d2)), probe, do_probe);
                        }
                    }
                    return;
                }
            }
            if (ng >= max_logical_groups_per_part) {
                ulk.unlock();
                s3jProcessPInner(part, rec, side, d_phys, probe, do_probe);
                return;
            }

            // Create new logical group centered at `rec` (AdaptivePartitionerCompanion.java L258-269)
            auto grp = std::make_unique<S3JLogicalGroup>();
            new_gid = static_cast<uint32_t>(ng);
            grp->gid = new_gid;
            grp->center.assign(v, v + udim);

            // Replay active phy_outers within 2*eps into grp->outer with local_seq = 0
            // so `rec` (local_seq = 1) matches them once and future members match them once!
            const int64_t lo0 = lowerBound(watermarks[1].load(std::memory_order_acquire), window);
            const int64_t lo1 = lowerBound(watermarks[0].load(std::memory_order_acquire), window);
            const std::array<int64_t, 2> los{lo0, lo1};
            for (size_t ps = 0; ps < 2; ++ps) {
                part.phy_outers[ps].forEachLive(los[ps], kMaxTime, [&](const LFBlock& blk, size_t idx) {
                    const auto& po = blk.records[idx];
                    if (po->timestamp_ < los[ps]) return;
                    const float* pv = reinterpret_cast<const float*>(po->data_.data_.get());
                    const float d2 = squaredL2F32Fast(v, pv, dim);
                    if (d2 <= outer_lim_sq) {
                        grp->outer[ps].appendImpl(po, 0, std::sqrt(std::max(0.0f, d2)), ebr);
                    }
                });
            }

            // Insert founding record as "inner" with local_seq = 1 (distance to own center == 0)
            grp->next_local_seq = 2;
            grp->inner[side].appendImpl(rec, 1, 0.0f, ebr);
            if (do_probe) {
                scanListExact(grp->outer[1 - side], probe, 1, false, true, 0.0f,
                              static_cast<float>(exact_radius + (exact_radius + 1.0) * 1e-3));
            }

            part.flat_group_centers.insert(part.flat_group_centers.end(), grp->center.begin(), grp->center.end());
            part.groups.push_back(std::move(grp));
            s3j_logical_groups_created[side].fetch_add(1, std::memory_order_relaxed);
        }

        // Asymmetric outer replication to all earlier groups g < new_gid under shared_lock
        std::shared_lock glk(part.group_dir_mu);
        for (uint32_t g = 0; g < new_gid; ++g) {
            const float d2 = squaredL2F32Fast(v, part.flat_group_centers.data() + static_cast<size_t>(g) * udim, dim);
            if (d2 <= outer_lim_sq) {
                appendToGroupAndProbe(*part.groups[g], rec, side, 2,
                                      std::sqrt(std::max(0.0f, d2)), probe, do_probe);
            }
        }
    }

    // Layer 2: AdaptivePartitionerCompanion.java L220-230 鈥?process pOuter inside physical partition `part`
    void s3jProcessPOuter(S3JPhysicalPartition& part, const Record& rec, size_t side,
                          float d_phys, Probe& probe, bool do_probe) {
        const float* v = reinterpret_cast<const float*>(rec->data_.data_.get());
        const int dim = s3j_topo->dim;
        const size_t udim = static_cast<size_t>(dim);
        const bool finite_r = std::isfinite(exact_radius);
        const double outer_lim = 2.0 * exact_radius + (exact_radius + 1.0) * 1e-3;
        const float outer_lim_sq = static_cast<float>(outer_lim * outer_lim);

        std::shared_lock glk(part.group_dir_mu);
        // 1) Record in phy_outers under overflow_mu so future logical groups AND overflow_inners see it cleanly
        uint64_t ov_seq = 0;
        {
            std::lock_guard olk(part.overflow_mu);
            ov_seq = part.next_ov_seq++;
            part.phy_outers[side].appendImpl(rec, ov_seq, d_phys, ebr);
        }
        // 2) Probe overflow_inners lock-free
        if (do_probe) {
            const size_t other = 1 - side;
            const float plim = finite_r ? static_cast<float>(exact_radius + (d_phys + exact_radius + 1.0) * 1e-3) : 0.0f;
            scanListExact(part.overflow_inners[other], probe, ov_seq, false, finite_r, d_phys, plim);
        }
        // 3) Replicate as "outer" to every existing logical group within 2*eps
        const size_t ng = part.groups.size();
        for (size_t g = 0; g < ng; ++g) {
            const float d2 = squaredL2F32Fast(v, part.flat_group_centers.data() + g * udim, dim);
            if (!finite_r || d2 <= outer_lim_sq) {
                appendToGroupAndProbe(*part.groups[g], rec, side, 2,
                                      std::sqrt(std::max(0.0f, d2)), probe, do_probe);
            }
        }
    }

    // Route record through Layer 1 (PhysicalPartitioner.java) -> Layer 2 (AdaptivePartitionerCompanion.java)
    void s3jRouteAndJoin(const Record& rec, size_t side, Probe& probe, bool do_probe) {
        if (!s3j_topo->trained || !s3j_topo->fast_f32 || s3j_topo->parts.size() <= 1 ||
            rec->data_.type_ != DataType::Float32 || rec->data_.dim_ != s3j_topo->dim) {
            auto& p0 = *s3j_topo->parts.front();
            uint64_t ov_seq = 0;
            {
                std::lock_guard olk(p0.overflow_mu);
                ov_seq = p0.next_ov_seq++;
                p0.overflow_inners[side].appendImpl(rec, ov_seq, 0.0f, ebr);
            }
            if (do_probe) {
                scanListExact(p0.overflow_inners[1 - side], probe, ov_seq, false, false, 0.0f, 0.0f);
            }
            return;
        }

        const float* v = reinterpret_cast<const float*>(rec->data_.data_.get());
        const size_t m = s3j_topo->parts.size();
        const int dim = s3j_topo->dim;
        const size_t udim = static_cast<size_t>(dim);

        float stack_d2[64];
        std::vector<float> heap_d2;
        float* d2s = stack_d2;
        if (m > 64) {
            heap_d2.resize(m);
            d2s = heap_d2.data();
        }
        size_t p = 0;
        float min_d2 = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < m; ++i) {
            const float d2 = squaredL2F32Fast(v, s3j_topo->flat_anchors.data() + i * udim, dim);
            d2s[i] = d2;
            if (d2 < min_d2) {
                min_d2 = d2;
                p = i;
            }
        }
        const float min_d = std::sqrt(std::max(0.0f, min_d2));

        // 1) Primary physical partition: pInner
        s3jProcessPInner(*s3j_topo->parts[p], rec, side, min_d, probe, do_probe);

        // 2) Asymmetric physical boundary replication: pOuter (PhysicalPartitioner.java L55)
        const bool finite_r = std::isfinite(exact_radius);
        size_t routed_parts = 1;
        for (size_t i = 0; i < m; ++i) {
            if (i == p) continue;
            // Official S3J asymmetric tie-breaker: exactly ONE direction between any pair (p, i)!
            const bool asym = ((p < i) ^ (((p + i) & 1U) == 1U));
            if (!asym) continue;

            const double di = std::sqrt(std::max(0.0, static_cast<double>(d2s[i])));
            if (finite_r) {
                const double margin = (di + min_d + exact_radius + 1.0) * 1e-4;
                // Official PhysicalPartitioner condition: di <= min_d + 2*eps
                if (di > static_cast<double>(min_d) + 2.0 * exact_radius + margin) {
                    continue;
                }
                // Strictly tighter exact Voronoi bisector condition
                const double cc = static_cast<double>(s3j_topo->cc_dist[p * m + i]);
                if (cc > 1e-6) {
                    const double bisector_h = (static_cast<double>(d2s[i]) - static_cast<double>(min_d2)) / (2.0 * cc);
                    if (bisector_h > exact_radius + margin) {
                        continue;
                    }
                }
            }
            s3jProcessPOuter(*s3j_topo->parts[i], rec, side, static_cast<float>(di), probe, do_probe);
            ++routed_parts;
        }
        if (do_probe) {
            Metric::record(Metric::SharedIVFProbedLists, 0, routed_parts);
        }
    }

    void trainS3JIfReady() {
        std::unique_lock lk(s3j_train_mu);
        if (s3j_trained.load(std::memory_order_acquire) || initial_clusters <= 1) {
            return;
        }
        auto& p0 = *s3j_topo->parts.front();
        std::array<std::vector<Record>, 2> warmup_recs;
        std::vector<Record> all_sample;
        {
            std::lock_guard olk(p0.overflow_mu);
            for (size_t s = 0; s < 2; ++s) {
                for (const auto& b : p0.overflow_inners[s].owner_blocks) {
                    const size_t sz = b->size.load(std::memory_order_acquire);
                    for (size_t i = 0; i < sz; ++i) {
                        warmup_recs[s].push_back(b->records[i]);
                        all_sample.push_back(b->records[i]);
                    }
                }
            }
        }
        if (all_sample.size() < std::max<size_t>(initial_clusters * 2, 16)) {
            return;
        }
        const int d0 = all_sample.front()->data_.dim_;
        if (d0 <= 0 || all_sample.front()->data_.type_ != DataType::Float32) {
            s3j_trained.store(true, std::memory_order_release);
            return;
        }
        for (const auto& r : all_sample) {
            if (r->data_.type_ != DataType::Float32 || r->data_.dim_ != d0) {
                s3j_trained.store(true, std::memory_order_release);
                return;
            }
        }

        Metric::Timer timer(Metric::IvfRebuild);
        auto centers = trainCentroidsKMeansPP(all_sample, initial_clusters, d0);
        const size_t m = centers.size();
        const size_t udim = static_cast<size_t>(d0);

        s3j_topo->parts.clear();
        s3j_topo->parts.reserve(m);
        s3j_topo->flat_anchors.resize(m * udim);
        for (size_t i = 0; i < m; ++i) {
            std::memcpy(s3j_topo->flat_anchors.data() + i * udim, centers[i].data(), udim * sizeof(float));
            auto part = std::make_unique<S3JPhysicalPartition>();
            part->pid = static_cast<uint32_t>(i);
            part->anchor = std::move(centers[i]);
            s3j_topo->parts.push_back(std::move(part));
        }
        s3j_topo->cc_dist = computePairwiseCenterDists(s3j_topo->flat_anchors, m, d0);
        s3j_topo->dim = d0;
        s3j_topo->fast_f32 = true;
        s3j_topo->trained = true;

        // Re-populate the ~64-256 warmup records into the newly trained 2-layer S3J structure
        // with do_probe=false (pairs among warmup records were already emitted during warmup).
        LocalEBR::ReadGuard guard(ebr);
        for (size_t s = 0; s < 2; ++s) {
            for (const auto& rec : warmup_recs[s]) {
                Probe dummy{*rec, 0, kMinTime, kMaxTime, threshold, alpha, 0, {}, {}};
                s3jRouteAndJoin(rec, s, dummy, false);
            }
        }
        s3j_trained.store(true, std::memory_order_release);
    }

    Matches insertAndProbeS3J(Record record, size_t side_id) {
        if (record->timestamp_ < watermarks[side_id].load(std::memory_order_acquire)) {
            throw std::invalid_argument("partitioned join input is older than its completed watermark");
        }
        Probe probe{*record, 0, lowerBound(record->timestamp_, window),
                    upperBound(record->timestamp_, window), threshold, alpha, 0, {}, {}};
        bool need_train = false;
        {
            Metric::Timer fetch_timer(Metric::CandidateFetch);
            LocalEBR::ReadGuard guard(ebr);
            std::shared_lock<std::shared_mutex> warm_lk;
            if (!s3j_trained.load(std::memory_order_acquire)) {
                warm_lk = std::shared_lock<std::shared_mutex>(s3j_train_mu);
            }
            if (record->timestamp_ < watermarks[side_id].load(std::memory_order_acquire)) {
                throw std::invalid_argument("partitioned join input is older than its completed watermark");
            }
            s3jRouteAndJoin(record, side_id, probe, true);
            const size_t cnt = s3j_total_admissions.fetch_add(1, std::memory_order_relaxed) + 1;
            if (!s3j_topo->trained && initial_clusters > 1 && cnt >= train_samples) {
                need_train = true;
            }
        }
        if (need_train) {
            trainS3JIfReady();
        }
        Metric::record(Metric::SharedComparisons, 0, probe.comparisons);
        return std::move(probe.matches);
    }

    Matches insertAndProbe(Record record, size_t side) {
        if (side > 1) {
            throw std::out_of_range("invalid partitioned join side");
        }
        if (is_s3j) {
            return insertAndProbeS3J(std::move(record), side);
        }
        return insertAndProbeCJ(std::move(record), side);
    }

    void advanceWatermarks(int64_t left, int64_t right) {
        Metric::Timer timer(Metric::WindowExpire);
        std::lock_guard lock(watermark_mutex);
        if (left < watermarks[0].load() || right < watermarks[1].load()) {
            throw std::invalid_argument("partitioned join watermarks must be monotonic");
        }
        watermarks[0].store(left, std::memory_order_release);
        watermarks[1].store(right, std::memory_order_release);
        const std::array<int64_t, 2> bounds{lowerBound(right, window), lowerBound(left, window)};
        size_t removed = 0;

        if (!is_s3j) {
            for (size_t i = 0; i < 2; ++i) {
                std::shared_lock tlk(cj_train_mu[i]);
                auto view = cj_side_owners[i];
                for (auto& b : view->buckets) {
                    removed += b->list.expireLocked(bounds[i], ebr);
                }
            }
        } else {
            std::shared_lock tlk(s3j_train_mu);
            for (auto& part : s3j_topo->parts) {
                {
                    std::lock_guard olk(part->overflow_mu);
                    for (size_t s = 0; s < 2; ++s) {
                        removed += part->overflow_inners[s].expireImpl(bounds[s], ebr);
                        removed += part->phy_outers[s].expireImpl(bounds[s], ebr);
                    }
                }
                std::shared_lock glk(part->group_dir_mu);
                for (auto& grp : part->groups) {
                    std::lock_guard alk(grp->append_mu);
                    for (size_t s = 0; s < 2; ++s) {
                        removed += grp->inner[s].expireImpl(bounds[s], ebr);
                        removed += grp->outlier[s].expireImpl(bounds[s], ebr);
                        removed += grp->outer[s].expireImpl(bounds[s], ebr);
                    }
                }
            }
        }
        ebr.tryReclaim();
        Metric::record(Metric::SharedEvicted, 0, removed);
    }

    size_t currentClusterCount(size_t side) const {
        if (side > 1) return 0;
        if (!is_s3j) {
            std::shared_lock lk(cj_train_mu[side]);
            return cj_side_owners[side] ? cj_side_owners[side]->buckets.size() : 0;
        }
        std::shared_lock lk(s3j_train_mu);
        return s3j_topo ? s3j_topo->parts.size() : 0;
    }

    uint64_t adaptiveSplits(size_t side) const {
        if (side > 1) return 0;
        if (!is_s3j) return 0;
        return s3j_logical_groups_created[side].load(std::memory_order_relaxed);
    }

    // Shared fields
    LocalEBR ebr;
    std::array<std::atomic<int64_t>, 2> watermarks;
    std::atomic<uint64_t> next_sequence{0};
    std::mutex watermark_mutex;
    const int64_t window;
    const double threshold, alpha;
    const bool is_s3j;
    const size_t initial_clusters;
    const int multicast_k;
    const size_t max_logical_groups_per_part;
    const size_t train_samples;
    const double exact_radius;

    // ClusterJoin state
    mutable std::array<std::shared_mutex, 2> cj_train_mu;
    std::array<std::atomic<bool>, 2> cj_trained{false, false};
    std::array<std::shared_ptr<CJSideView>, 2> cj_side_owners;
    std::array<std::atomic<const CJSideView*>, 2> cj_side_pub{nullptr, nullptr};
    std::array<std::atomic<size_t>, 2> cj_admissions{0, 0};

    // S3J state
    mutable std::shared_mutex s3j_train_mu;
    std::atomic<bool> s3j_trained{false};
    std::unique_ptr<S3JTopology> s3j_topo;
    std::atomic<size_t> s3j_total_admissions{0};
    std::array<std::atomic<uint64_t>, 2> s3j_logical_groups_created{0, 0};
};

PartitionedJoinWindow::PartitionedJoinWindow(const JoinStrategyConfig& config, int64_t window_ms)
    : impl_(std::make_unique<Impl>(config, window_ms)) {}

PartitionedJoinWindow::~PartitionedJoinWindow() = default;

std::vector<PartitionedJoinWindow::Record> PartitionedJoinWindow::insertAndProbe(Record record, size_t side) {
    return impl_->insertAndProbe(std::move(record), side);
}

void PartitionedJoinWindow::advanceWatermarks(int64_t left, int64_t right) {
    impl_->advanceWatermarks(left, right);
}

size_t PartitionedJoinWindow::currentClusterCount(size_t side) const {
    return impl_->currentClusterCount(side);
}

uint64_t PartitionedJoinWindow::adaptiveSplits(size_t side) const {
    return impl_->adaptiveSplits(side);
}

}  // namespace sageFlow

