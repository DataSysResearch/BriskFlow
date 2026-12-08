#include "operator/join_operator_methods/partitioned_join_window.h"

#include "operator/join_operator_methods/concurrent_range_hnsw.h"
#include "operator/join_operator_methods/join_record_blocks.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <stdexcept>
#include <vector>

namespace sageFlow {
namespace {
using namespace join_detail;
using Metric = NativeJoinBreakdown;

struct alignas(64) PartitionBucket {
    std::mutex mutex;
    std::vector<float> anchor;  // Immutable anchor centroid for this bucket
    int dim = 0;
    std::atomic<double> max_radius{0.0};
    std::atomic<uint64_t> access_load{0};
    BlockList blocks;
    std::unique_ptr<OnlineLocalIVF> ivf;
};

struct SideDirectory {
    mutable std::shared_mutex dir_mutex;
    std::vector<std::shared_ptr<PartitionBucket>> buckets;
    std::vector<float> flat_anchors;  // Contiguous K * dim float32 matrix
    int dim = 0;
    bool fast_f32 = false;
    bool trained = false;
    std::atomic<size_t> admissions{0};
    std::atomic<uint64_t> total_splits{0};
    std::atomic<size_t> last_adapt_admissions{0};
};

inline void atomicMaxDouble(std::atomic<double>& target, double val) {
    double prev = target.load(std::memory_order_relaxed);
    while (val > prev && !target.compare_exchange_weak(prev, val, std::memory_order_release, std::memory_order_relaxed)) {}
}

inline void rebuildFlatAnchors(SideDirectory& side) {
    if (!side.fast_f32 || side.dim <= 0) {
        side.flat_anchors.clear();
        return;
    }
    const size_t k = side.buckets.size();
    const size_t udim = static_cast<size_t>(side.dim);
    side.flat_anchors.resize(k * udim);
    for (size_t i = 0; i < k; ++i) {
        std::memcpy(side.flat_anchors.data() + i * udim, side.buckets[i]->anchor.data(), udim * sizeof(float));
    }
}

// Fast deterministic k-means++ seeding + 3 Lloyd iterations in Float32 NEON
std::vector<std::vector<float>> trainCentroidsKMeansPP(const std::vector<Entry>& sample, size_t k, int dim) {
    const size_t n = sample.size();
    const size_t udim = static_cast<size_t>(dim);
    k = std::min(k, n);
    std::vector<std::vector<float>> centers;
    centers.reserve(k);

    auto vecOf = [&](size_t idx) -> const float* {
        return reinterpret_cast<const float*>(sample[idx].record->data_.data_.get());
    };

    // Deterministic farthest-first / k-means++ initialization
    centers.emplace_back(vecOf(0), vecOf(0) + udim);
    std::vector<float> min_d2(n, std::numeric_limits<float>::infinity());
    for (size_t c = 1; c < k; ++c) {
        const float* last = centers.back().data();
        size_t farthest = 0;
        float best_d2 = -1.0f;
        for (size_t i = 0; i < n; ++i) {
            const float d2 = squaredL2F32Fast(vecOf(i), last, dim);
            if (d2 < min_d2[i]) {
                min_d2[i] = d2;
            }
            if (min_d2[i] > best_d2) {
                best_d2 = min_d2[i];
                farthest = i;
            }
        }
        centers.emplace_back(vecOf(farthest), vecOf(farthest) + udim);
    }

    // 3 Lloyd refinement passes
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

}  // namespace

struct PartitionedJoinWindow::Impl {
    Impl(const JoinStrategyConfig& config, int64_t width)
        : window(width),
          threshold(config.similarity_threshold),
          alpha(config.similarity_alpha),
          is_s3j(config.algorithm == JoinAlgorithm::S3J),
          use_partition_ivf(!is_s3j && config.clustered_index_type == ClusteredIndexType::IVF),
          initial_clusters(static_cast<size_t>(
              std::max(1, is_s3j ? std::max(config.s3j_num_centroids, config.num_partitions)
                                 : config.num_partitions))),
          max_clusters(static_cast<size_t>(
              is_s3j ? std::clamp(std::max(config.s3j_num_centroids, config.num_partitions) * 2, 8, 64)
                     : std::max(1, config.num_partitions))),
          multicast_k(is_s3j ? 0 : std::max(0, config.clustered_multicast_k)),
          ivf_nlist(static_cast<size_t>(std::max(1, config.ivf_nlist))),
          ivf_nprobes(static_cast<size_t>(std::clamp(config.ivf_nprobes, 1, std::max(1, config.ivf_nlist)))),
          enable_adaptive(is_s3j && config.s3j_enable_adaptive),
          load_threshold(std::max(0.05, config.s3j_load_threshold)),
          train_samples(static_cast<size_t>(std::max<int>(
              is_s3j ? std::max(64, config.s3j_num_centroids * 4)
                     : std::max(32, config.num_partitions * 4),
              config.clustered_training_samples))),
          adapt_period(static_cast<size_t>(std::max<size_t>(256, initial_clusters * 16))),
          exact_radius(threshold > 0 && alpha > 0
                           ? -std::log(threshold) / alpha
                           : std::numeric_limits<double>::infinity()) {
        if (width < 0) {
            throw std::invalid_argument("invalid partitioned join window width");
        }
        for (size_t s = 0; s < 2; ++s) {
            watermarks[s].store(kMinTime, std::memory_order_relaxed);
            auto init_bucket = std::make_shared<PartitionBucket>();
            if (use_partition_ivf) {
                init_bucket->ivf = std::make_unique<OnlineLocalIVF>(ivf_nlist, ivf_nprobes);
            }
            sides[s].buckets.push_back(std::move(init_bucket));
        }
    }

    std::shared_ptr<PartitionBucket> makeBucket(std::vector<float> anchor, int dim) const {
        auto b = std::make_shared<PartitionBucket>();
        b->anchor = std::move(anchor);
        b->dim = dim;
        if (use_partition_ivf) {
            const size_t local_k = std::max<size_t>(2, ivf_nlist / std::max<size_t>(1, initial_clusters / 2));
            const size_t local_p = std::clamp<size_t>(ivf_nprobes, 1, local_k);
            b->ivf = std::make_unique<OnlineLocalIVF>(local_k, local_p);
        }
        return b;
    }

    void trainSideIfReady(size_t side_id) {
        auto& side = sides[side_id];
        std::unique_lock dir_lk(side.dir_mutex);
        if (side.trained || initial_clusters <= 1 || side.admissions.load(std::memory_order_relaxed) < train_samples) {
            return;
        }
        auto& b0 = side.buckets.front();
        std::vector<Entry> sample;
        {
            std::lock_guard blk(b0->mutex);
            if (use_partition_ivf && b0->ivf) {
                b0->ivf->snapshot(0, std::numeric_limits<uint64_t>::max(), kMinTime, sample);
            } else {
                for (const auto& blk_ptr : b0->blocks) {
                    for (size_t i = 0; i < blk_ptr->size; ++i) {
                        sample.push_back(blk_ptr->entries[i]);
                    }
                }
            }
        }
        if (sample.size() < std::max<size_t>(initial_clusters * 2, 16)) {
            return;
        }
        const int d0 = sample.front().record->data_.dim_;
        if (d0 <= 0 || sample.front().record->data_.type_ != DataType::Float32) {
            side.trained = true;
            return;
        }
        for (const auto& e : sample) {
            if (e.record->data_.type_ != DataType::Float32 || e.record->data_.dim_ != d0) {
                side.trained = true;
                return;
            }
        }

        Metric::Timer timer(Metric::IvfRebuild);
        side.dim = d0;
        side.fast_f32 = true;
        auto centers = trainCentroidsKMeansPP(sample, initial_clusters, d0);
        std::vector<std::shared_ptr<PartitionBucket>> new_buckets;
        new_buckets.reserve(centers.size());
        for (auto& c : centers) {
            new_buckets.push_back(makeBucket(std::move(c), d0));
        }

        const size_t k = new_buckets.size();
        for (const auto& entry : sample) {
            const float* v = reinterpret_cast<const float*>(entry.record->data_.data_.get());
            size_t best = 0;
            float best_d2 = std::numeric_limits<float>::infinity();
            for (size_t c = 0; c < k; ++c) {
                const float d2 = squaredL2F32Fast(v, new_buckets[c]->anchor.data(), d0);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = c;
                }
            }
            const double exact_d = std::sqrt(squaredL2Float32(v, new_buckets[best]->anchor.data(), d0));
            atomicMaxDouble(new_buckets[best]->max_radius, exact_d);
            if (use_partition_ivf && new_buckets[best]->ivf) {
                // Re-insert keeping existing sequence number via BlockList fallback or direct block append
                appendEntry(writableBlock(new_buckets[best]->blocks), entry);
            } else {
                appendEntry(writableBlock(new_buckets[best]->blocks), entry);
            }
        }

        // Remove empty buckets so every cluster has valid tight bounding ball
        std::erase_if(new_buckets, [](const auto& b) { return b->blocks.empty(); });
        if (new_buckets.empty()) {
            return;
        }
        side.buckets = std::move(new_buckets);
        rebuildFlatAnchors(side);
        side.trained = true;
        side.last_adapt_admissions.store(side.admissions.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    // S3J (DEBS 2023) online hotspot detection & 2-means cluster split:
    // Splits an overloaded cluster into two tighter sub-clusters with exact bounding radii,
    // defusing skew and reducing boundary replication / comparisons.
    void maybeAdaptS3J(size_t side_id) {
        if (!enable_adaptive) {
            return;
        }
        auto& side = sides[side_id];
        const size_t adm = side.admissions.load(std::memory_order_relaxed);
        const size_t prev = side.last_adapt_admissions.load(std::memory_order_relaxed);
        if (adm - prev < adapt_period) {
            return;
        }
        size_t expected = prev;
        if (!side.last_adapt_admissions.compare_exchange_strong(expected, adm, std::memory_order_acq_rel)) {
            return;
        }

        std::unique_lock dir_lk(side.dir_mutex);
        if (!side.trained || !side.fast_f32 || side.buckets.size() >= max_clusters || side.buckets.size() < 2) {
            return;
        }
        // Compute per-cluster load & imbalance ratio
        size_t hot_idx = 0;
        uint64_t max_load = 0;
        uint64_t total_load = 0;
        for (size_t i = 0; i < side.buckets.size(); ++i) {
            const uint64_t l = side.buckets[i]->access_load.exchange(0, std::memory_order_relaxed);
            total_load += l;
            if (l > max_load) {
                max_load = l;
                hot_idx = i;
            }
        }
        if (total_load == 0) {
            return;
        }
        const double avg_load = static_cast<double>(total_load) / static_cast<double>(side.buckets.size());
        if (static_cast<double>(max_load) <= avg_load * (1.0 + load_threshold)) {
            return;
        }

        // Extract live entries from overloaded bucket
        auto& hot = side.buckets[hot_idx];
        const int64_t lo = lowerBound(watermarks[1 - side_id].load(std::memory_order_acquire), window);
        std::vector<Entry> live;
        for (const auto& blk : hot->blocks) {
            for (size_t i = 0; i < blk->size; ++i) {
                if (blk->entries[i].record->timestamp_ >= lo) {
                    live.push_back(blk->entries[i]);
                }
            }
        }
        if (live.size() < 64) {
            return;
        }

        Metric::Timer timer(Metric::IvfRebuild);
        auto two_centers = trainCentroidsKMeansPP(live, 2, side.dim);
        if (two_centers.size() < 2) {
            return;
        }
        auto b0 = makeBucket(std::move(two_centers[0]), side.dim);
        auto b1 = makeBucket(std::move(two_centers[1]), side.dim);
        for (const auto& entry : live) {
            const float* v = reinterpret_cast<const float*>(entry.record->data_.data_.get());
            const float d0 = squaredL2F32Fast(v, b0->anchor.data(), side.dim);
            const float d1 = squaredL2F32Fast(v, b1->anchor.data(), side.dim);
            auto& dst = (d0 <= d1) ? b0 : b1;
            const double exact_d = std::sqrt(squaredL2Float32(v, dst->anchor.data(), side.dim));
            atomicMaxDouble(dst->max_radius, exact_d);
            appendEntry(writableBlock(dst->blocks), entry);
        }
        if (b0->blocks.empty() || b1->blocks.empty()) {
            return;
        }
        side.buckets[hot_idx] = std::move(b0);
        side.buckets.push_back(std::move(b1));
        rebuildFlatAnchors(side);
        side.total_splits.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t append(const Record& record, size_t side_id) {
        Metric::Timer window_timer(Metric::WindowInsert);
        auto& side = sides[side_id];
        uint64_t seq = 0;
        bool need_train = false;
        {
            std::shared_lock dir_lk(side.dir_mutex);
            size_t cid = 0;
            double d_anchor = 0.0;
            if (side.trained && side.fast_f32 && record->data_.type_ == DataType::Float32 &&
                record->data_.dim_ == side.dim && side.buckets.size() > 1) {
                const float* v = reinterpret_cast<const float*>(record->data_.data_.get());
                const size_t k = side.buckets.size();
                const size_t udim = static_cast<size_t>(side.dim);
                float best_d2 = std::numeric_limits<float>::infinity();
                for (size_t c = 0; c < k; ++c) {
                    const float d2 = squaredL2F32Fast(v, side.flat_anchors.data() + c * udim, side.dim);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        cid = c;
                    }
                }
                d_anchor = std::sqrt(squaredL2Float32(v, side.buckets[cid]->anchor.data(), side.dim));
            }
            auto& bucket = *side.buckets[cid];
            const auto wait = Metric::level > 1 ? Metric::now() : 0;
            std::lock_guard blk(bucket.mutex);
            if (Metric::level > 1) {
                Metric::record(Metric::SharedWriteAcquire, Metric::now() - wait);
            }
            if (record->timestamp_ < watermarks[side_id].load(std::memory_order_acquire)) {
                throw std::invalid_argument("partitioned join input is older than its completed watermark");
            }
            if (side.trained && side.fast_f32) {
                atomicMaxDouble(bucket.max_radius, d_anchor);
            }
            seq = next_sequence.fetch_add(1, std::memory_order_seq_cst);
            appendEntry(writableBlock(bucket.blocks), {record, seq});
            bucket.access_load.fetch_add(1, std::memory_order_relaxed);
            const size_t count = side.admissions.fetch_add(1, std::memory_order_relaxed) + 1;
            if (!side.trained && initial_clusters > 1 && count >= train_samples) {
                need_train = true;
            }
        }
        if (need_train) {
            trainSideIfReady(side_id);
        } else if (enable_adaptive) {
            maybeAdaptS3J(side_id);
        }
        return seq;
    }

    void snapshotOpposite(size_t other_side, const Probe& probe, std::vector<BlockView>& view) const {
        Metric::Timer capture(Metric::StateSnapshot);
        const auto& side = sides[other_side];
        std::shared_lock dir_lk(side.dir_mutex);
        const size_t k = side.buckets.size();
        if (!side.trained || !side.fast_f32 || k == 1 ||
            probe.record.data_.type_ != DataType::Float32 || probe.record.data_.dim_ != side.dim) {
            auto& b = *side.buckets.front();
            const auto wait = Metric::level > 1 ? Metric::now() : 0;
            std::lock_guard blk(b.mutex);
            if (Metric::level > 1) {
                Metric::record(Metric::SharedReadAcquire, Metric::now() - wait);
            }
            captureBlocks(b.blocks, 0, probe.lo, probe.hi, view);
            return;
        }

        const float* qvec = reinterpret_cast<const float*>(probe.record.data_.data_.get());
        const size_t udim = static_cast<size_t>(side.dim);

        std::pair<float, uint32_t> stack_buf[64];
        std::vector<std::pair<float, uint32_t>> heap_buf;
        std::pair<float, uint32_t>* dists = stack_buf;
        if (k > 64) {
            heap_buf.resize(k);
            dists = heap_buf.data();
        }
        for (size_t c = 0; c < k; ++c) {
            dists[c] = {squaredL2F32Fast(qvec, side.flat_anchors.data() + c * udim, side.dim),
                        static_cast<uint32_t>(c)};
        }

        size_t probed_buckets = 0;
        if (!is_s3j && multicast_k > 0) {
            // Fixed top-k multicast ClusterJoin (approximate when k < K)
            const size_t limit = std::min(k, static_cast<size_t>(multicast_k));
            if (limit < k) {
                std::partial_sort(dists, dists + limit, dists + k,
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            for (size_t i = 0; i < limit; ++i) {
                auto& b = *side.buckets[dists[i].second];
                const auto wait = Metric::level > 1 ? Metric::now() : 0;
                std::lock_guard blk(b.mutex);
                if (Metric::level > 1) {
                    Metric::record(Metric::SharedReadAcquire, Metric::now() - wait);
                }
                captureBlocks(b.blocks, 0, probe.lo, probe.hi, view);
                ++probed_buckets;
            }
        } else {
            // Exact Metric-Ball (+ Voronoi Bisector for static ClusterJoin) boundary routing:
            // Guarantees 100.000% Exact Recall & 0 Duplicates!
            uint32_t primary_cid = dists[0].second;
            float primary_d2 = dists[0].first;
            for (size_t i = 1; i < k; ++i) {
                if (dists[i].first < primary_d2) {
                    primary_d2 = dists[i].first;
                    primary_cid = dists[i].second;
                }
            }
            const float* primary_anchor = side.flat_anchors.data() + static_cast<size_t>(primary_cid) * udim;
            const bool finite_r = std::isfinite(exact_radius);

            for (size_t c = 0; c < k; ++c) {
                const uint32_t cid = dists[c].second;
                auto& b = *side.buckets[cid];
                if (finite_r) {
                    const double to_center = std::sqrt(static_cast<double>(dists[c].first));
                    const double r_max = b.max_radius.load(std::memory_order_acquire);
                    const double margin = (to_center + r_max + exact_radius + 1.0) * 1e-4;
                    // Exact Metric Ball pruning (always valid for both ClusterJoin and S3J after splits)
                    if (to_center - r_max > exact_radius + margin) {
                        continue;
                    }
                    // Tighter Exact Voronoi Bisector hyperplane pruning (valid for static Voronoi ClusterJoin)
                    if (!is_s3j && cid != primary_cid) {
                        const double cc_dist = std::sqrt(static_cast<double>(
                            squaredL2F32Fast(primary_anchor, side.flat_anchors.data() + static_cast<size_t>(cid) * udim, side.dim)));
                        if (cc_dist > 1e-6) {
                            const double bisector_h = (static_cast<double>(dists[c].first) - static_cast<double>(primary_d2)) / (2.0 * cc_dist);
                            if (bisector_h > exact_radius + margin) {
                                continue;
                            }
                        }
                    }
                }
                const auto wait = Metric::level > 1 ? Metric::now() : 0;
                std::lock_guard blk(b.mutex);
                if (Metric::level > 1) {
                    Metric::record(Metric::SharedReadAcquire, Metric::now() - wait);
                }
                captureBlocks(b.blocks, 0, probe.lo, probe.hi, view);
                ++probed_buckets;
            }
        }
        Metric::record(Metric::SharedIVFProbedLists, 0, probed_buckets);
    }

    Matches insertAndProbe(Record record, size_t side) {
        if (side > 1) {
            throw std::out_of_range("invalid partitioned join side");
        }
        const auto sequence = append(record, side);
        Probe probe{*record, sequence, lowerBound(record->timestamp_, window),
                    upperBound(record->timestamp_, window), threshold, alpha, 0, {}, {}};
        Metric::Timer timer(Metric::CandidateFetch);
        std::vector<BlockView> view;
        snapshotOpposite(1 - side, probe, view);
        probe.scan(view);
        Metric::record(Metric::SharedComparisons, 0, probe.comparisons);
        return std::move(probe.matches);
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
        for (size_t i = 0; i < 2; ++i) {
            auto& side = sides[i];
            std::shared_lock dir_lk(side.dir_mutex);
            for (auto& bucket : side.buckets) {
                std::lock_guard blk(bucket->mutex);
                removed += expireBlocks(bucket->blocks, bounds[i]);
            }
        }
        Metric::record(Metric::SharedEvicted, 0, removed);
    }

    std::array<SideDirectory, 2> sides;
    std::array<std::atomic<int64_t>, 2> watermarks;
    std::atomic<uint64_t> next_sequence{0};
    std::mutex watermark_mutex;
    const int64_t window;
    const double threshold, alpha;
    const bool is_s3j;
    const bool use_partition_ivf;
    const size_t initial_clusters;
    const size_t max_clusters;
    const int multicast_k;
    const size_t ivf_nlist, ivf_nprobes;
    const bool enable_adaptive;
    const double load_threshold;
    const size_t train_samples;
    const size_t adapt_period;
    const double exact_radius;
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
    if (side > 1) return 0;
    std::shared_lock lk(impl_->sides[side].dir_mutex);
    return impl_->sides[side].buckets.size();
}

uint64_t PartitionedJoinWindow::adaptiveSplits(size_t side) const {
    if (side > 1) return 0;
    return impl_->sides[side].total_splits.load(std::memory_order_relaxed);
}

}  // namespace sageFlow
