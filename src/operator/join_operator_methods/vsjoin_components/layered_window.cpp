#include "operator/join_operator_methods/vsjoin_components/layered_window.h"

#include "operator/join_operator_methods/concurrent_range_hnsw.h"
#include "operator/join_operator_methods/join_record_blocks.h"
#include "operator/join_operator_methods/vsjoin_components/frozen_segments.h"
#include "operator/join_operator_methods/vsjoin_components/quantized_range.h"
#include "utils/logger.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <future>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_set>

namespace sageFlow {
namespace {
using Metric = NativeJoinBreakdown;
using namespace join_detail;

struct alignas(64) Shard {
    std::mutex mutex;
    BlockList blocks;
};

struct Posting {
    Entry entry;
    double distance;
};

struct List {
    VSJoinLayeredWindow::Record centroid;
    std::vector<Posting> postings;
    int64_t min_time = kMaxTime;
    int64_t max_time = kMinTime;

    void add(Entry entry, double distance) {
        min_time = std::min(min_time, entry.record->timestamp_);
        max_time = std::max(max_time, entry.record->timestamp_);
        postings.push_back({std::move(entry), distance});
    }
};

struct FrozenRange {
    FrozenRange(uint64_t rid, std::vector<Entry> records, bool pack)
        : range_id(rid), entries(std::move(records)) {
        times.reserve(entries.size());
        for (const auto& entry : entries) {
            const auto ts = entry.record->timestamp_;
            times.push_back(ts);
            min_time = std::min(min_time, ts);
            max_time = std::max(max_time, ts);
        }
        if (pack) {
            quantized.pack(entries);
        }
    }

    uint64_t range_id = 0;
    std::vector<Entry> entries;
    std::vector<int64_t> times;
    QuantizedRange quantized;
    int64_t min_time = kMaxTime;
    int64_t max_time = kMinTime;
};

struct Generation {
    uint64_t cut = 0;  // Exclusive: all admitted sequence numbers below cut were considered.
    std::array<std::vector<List>, 2> sides;
    std::array<std::vector<std::shared_ptr<const FrozenRange>>, 2> ranges;
    std::array<std::vector<std::shared_ptr<const FrozenIvfSegment>>, 2> ivf_segments;
    std::array<std::vector<std::shared_ptr<const FrozenHnswSegment>>, 2> hnsw_segments;
};

// Lock-free Epoch-Based Reclamation (EBR) for immutable Generation publication.
class GenerationEBR {
public:
    static constexpr size_t kMaxSlots = 256;
    static constexpr uint64_t kInactive = std::numeric_limits<uint64_t>::max();

    struct alignas(64) ReaderSlot {
        std::atomic<bool> claimed{false};
        std::atomic<uint64_t> epoch{kInactive};
    };

    class ReadGuard {
    public:
        ReadGuard(GenerationEBR& ebr) : ebr_(&ebr) {
            slot_ = ebr.acquireSlot();
            if (slot_) {
                const uint64_t e = ebr.global_epoch_.load(std::memory_order_acquire);
                slot_->epoch.store(e, std::memory_order_seq_cst);
                gen_ = ebr.current_.load(std::memory_order_seq_cst);
            } else {
                fallback_lock_ = std::shared_lock<std::shared_mutex>(ebr.fallback_mutex_);
                gen_ = ebr.current_.load(std::memory_order_acquire);
            }
        }

        ~ReadGuard() {
            if (slot_) {
                slot_->epoch.store(kInactive, std::memory_order_release);
                slot_->claimed.store(false, std::memory_order_release);
            }
        }

        ReadGuard(const ReadGuard&) = delete;
        ReadGuard& operator=(const ReadGuard&) = delete;

        const Generation* get() const { return gen_; }

    private:
        GenerationEBR* ebr_ = nullptr;
        ReaderSlot* slot_ = nullptr;
        std::shared_lock<std::shared_mutex> fallback_lock_;
        const Generation* gen_ = nullptr;
    };

    GenerationEBR() = default;

    ~GenerationEBR() {
        const Generation* cur = current_.exchange(nullptr, std::memory_order_acq_rel);
        delete cur;
        for (auto& item : retired_) {
            delete item.ptr;
        }
        retired_.clear();
    }

    const Generation* currentUnsafe() const {
        return current_.load(std::memory_order_acquire);
    }

    void publish(std::unique_ptr<Generation> next) {
        const Generation* raw_next = next.release();
        const Generation* old = current_.exchange(raw_next, std::memory_order_seq_cst);
        const uint64_t retired_epoch = global_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (old != nullptr) {
            retired_.push_back({old, retired_epoch});
        }
        reclaim();
    }

    void reclaim() {
        if (retired_.empty()) {
            return;
        }
        uint64_t min_epoch = global_epoch_.load(std::memory_order_seq_cst);
        for (size_t i = 0; i < kMaxSlots; ++i) {
            const uint64_t e = slots_[i].epoch.load(std::memory_order_seq_cst);
            if (e < min_epoch) {
                min_epoch = e;
            }
        }
        std::unique_lock<std::shared_mutex> fallback_barrier(fallback_mutex_, std::try_to_lock);
        if (!fallback_barrier.owns_lock()) {
            return;
        }
        size_t keep = 0;
        for (size_t i = 0; i < retired_.size(); ++i) {
            if (retired_[i].retire_epoch < min_epoch) {
                delete retired_[i].ptr;
            } else {
                retired_[keep++] = retired_[i];
            }
        }
        retired_.resize(keep);
    }

private:
    struct Retired {
        const Generation* ptr;
        uint64_t retire_epoch;
    };

    ReaderSlot* acquireSlot() {
        const size_t start = std::hash<std::thread::id>{}(std::this_thread::get_id()) % kMaxSlots;
        for (size_t step = 0; step < kMaxSlots; ++step) {
            auto& slot = slots_[(start + step) % kMaxSlots];
            bool expected = false;
            if (!slot.claimed.load(std::memory_order_relaxed) &&
                slot.claimed.compare_exchange_strong(expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
                return &slot;
            }
        }
        return nullptr;
    }

    std::atomic<const Generation*> current_{nullptr};
    std::atomic<uint64_t> global_epoch_{1};
    std::array<ReaderSlot, kMaxSlots> slots_{};
    std::shared_mutex fallback_mutex_;
    std::vector<Retired> retired_;
};

}  // namespace

struct VSJoinLayeredWindow::Impl {
    Impl(const JoinStrategyConfig& config, size_t owners, int64_t width)
        : shard_count(owners * 2), shards(std::make_unique<Shard[]>(shard_count)),
          window(width), vector_dim(static_cast<size_t>(std::max(1, config.dimension))),
          threshold(config.similarity_threshold), alpha(config.similarity_alpha),
          local_type(config.vsjoin_local_index_type),
          global_type(config.vsjoin_global_index_type),
          lists(config.vsjoin_global_index_type == VSJoinIndexType::IVF ? std::max(1, config.ivf_nlist) : 1),
          ivf_nprobes(static_cast<size_t>(std::clamp(config.ivf_nprobes, 1, std::max(1, config.ivf_nlist)))),
          hnsw_m(config.hnsw_m),
          hnsw_ef_construction(config.hnsw_ef_construction),
          hnsw_ef_search(config.hnsw_ef_search),
          layout(config.vsjoin_global_layout),
          rebuild_threshold(config.vsjoin_rebuild_threshold),
          compact_threshold(config.vsjoin_compact_threshold > 0
                                ? config.vsjoin_compact_threshold
                                : std::max<size_t>(512, config.vsjoin_rebuild_threshold)),
          async_l2_compaction(config.vsjoin_rebuild_interval_ms > 0 &&
                              config.vsjoin_global_layout != VSJoinGlobalLayout::REBUILD &&
                              (config.vsjoin_global_index_type != VSJoinIndexType::BRUTEFORCE ||
                               config.vsjoin_global_layout == VSJoinGlobalLayout::ADAPTIVE)),
          interval(config.vsjoin_rebuild_interval_ms) {
        if (!owners || width < 0 || lists < 1 || !rebuild_threshold) {
            throw std::invalid_argument("invalid VSJoin layered window configuration");
        }
        if (local_type == VSJoinIndexType::IVF) {
            const size_t local_nlist = static_cast<size_t>(std::max(1, config.ivf_nlist));
            const size_t local_nprobes = static_cast<size_t>(std::clamp(config.ivf_nprobes, 1, std::max(1, config.ivf_nlist)));
            for (size_t s = 0; s < 2; ++s) {
                local_ivf[s] = std::make_unique<OnlineLocalIVF>(local_nlist, local_nprobes);
            }
        } else if (local_type == VSJoinIndexType::HNSW) {
            for (size_t s = 0; s < 2; ++s) {
                local_hnsw[s] = std::make_unique<ConcurrentRangeHNSW>(
                    config.hnsw_m, config.hnsw_ef_construction, config.hnsw_ef_search);
            }
        }
        for (auto& watermark : watermarks) {
            watermark.store(kMinTime, std::memory_order_relaxed);
        }
        if (async_l2_compaction) {
            compactor = std::jthread([this](std::stop_token stop) {
                std::unique_lock lock(compact_wake_mutex);
                while (!stop.stop_requested()) {
                    compact_wake.wait_for(lock, stop, interval, [&] {
                        return compact_requested.load(std::memory_order_acquire);
                    });
                    if (stop.stop_requested()) {
                        break;
                    }
                    compact_requested.store(false, std::memory_order_release);
                    lock.unlock();
                    try {
                        while (!stop.stop_requested() && runAsyncL2CompactionOnce()) {}
                    } catch (const std::exception& error) {
                        SAGEFLOW_LOG_ERROR("VSJOIN", "Async L2 compaction failed: {}", error.what());
                    }
                    lock.lock();
                }
            });
        }
        if (interval.count() > 0) {
            rebuilder = std::jthread([this](std::stop_token stop) {
                std::unique_lock lock(wake_mutex);
                while (!stop.stop_requested()) {
                    wake.wait_for(lock, stop, interval, [&] {
                        return next_sequence.load() - published_cut.load() >= rebuild_threshold;
                    });
                    if (stop.stop_requested()) {
                        break;
                    }
                    lock.unlock();
                    try {
                        rebuild();
                    } catch (const std::exception& error) {
                        SAGEFLOW_LOG_ERROR("VSJOIN", "Global rebuild failed: {}", error.what());
                        lock.lock();
                        wake.wait_for(lock, stop, interval, [] { return false; });
                        continue;
                    }
                    lock.lock();
                }
            });
        }
    }

    uint64_t append(const Record& record, size_t side, size_t owner) {
        Metric::Timer total(Metric::WindowInsert);
        uint64_t sequence = 0;
        if (local_type == VSJoinIndexType::BRUTEFORCE) {
            auto& shard = shards[2 * owner + side];
            Metric::Timer index(Metric::IndexInsert);
            std::lock_guard lock(shard.mutex);
            if (record->timestamp_ < watermarks[side].load()) {
                throw std::invalid_argument("VSJoin input is older than its completed watermark");
            }
            auto& block = writableBlock(shard.blocks);
            sequence = next_sequence.fetch_add(1);
            appendEntry(block, {record, sequence});
        } else if (local_type == VSJoinIndexType::IVF) {
            Metric::Timer index(Metric::IndexInsert);
            sequence = local_ivf[side]->insertAndAssignSequence(record, next_sequence, watermarks[side]);
        } else {
            if (record->timestamp_ < watermarks[side].load(std::memory_order_acquire)) {
                throw std::invalid_argument("VSJoin input is older than its completed watermark");
            }
            Metric::Timer index(Metric::IndexInsert);
            sequence = local_hnsw[side]->insertAndAssignSequence(record, next_sequence);
        }
        if (interval.count() > 0 && (sequence + 1) % rebuild_threshold == 0) {
            wake.notify_one();
        }
        return sequence;
    }

    void snapshot(size_t side, uint64_t cut, int64_t lo, int64_t hi,
                  std::vector<BlockView>& view) const {
        for (size_t id = side; id < shard_count; id += 2) {
            auto& shard = shards[id];
            std::lock_guard lock(shard.mutex);
            captureBlocks(shard.blocks, cut, lo, hi, view);
        }
    }

    void scanFrozen(Probe& probe, const std::vector<std::shared_ptr<const FrozenRange>>& ranges,
                    QuantizedQuery& query, uint64_t& screened, uint64_t& rejected) const {
        for (const auto& range : ranges) {
            if (range->min_time > probe.hi || range->max_time < probe.lo) {
                continue;
            }
            scanQuantizedEntries(probe, range->entries, range->times, range->quantized, query, screened, rejected);
        }
    }

    Matches insertAndProbe(Record record, size_t side, size_t owner) {
        if (side > 1 || owner >= shard_count / 2) {
            throw std::out_of_range("invalid VSJoin side or owner");
        }
        const auto sequence = append(record, side, owner);
        const auto lo = lowerBound(record->timestamp_, window);
        const auto hi = upperBound(record->timestamp_, window);
        const auto other = 1 - side;
        GenerationEBR::ReadGuard gen_guard(global_ebr);
        const Generation* generation = gen_guard.get();
        const auto cut = generation ? generation->cut : 0;
        Probe probe{*record, sequence, lo, hi, threshold, alpha, 0, {}, {}};
        Metric::Timer query(Metric::CandidateFetch);
        if (generation) {
            Metric::Timer timer(Metric::GlobalQuery);
            QuantizedQuery qquery{probe.record.data_, probe.reject_above, {}, std::numeric_limits<int>::min(), false, 0, 0};
            uint64_t screened = 0, rejected = 0;

            if (!generation->ranges[other].empty()) {
                scanFrozen(probe, generation->ranges[other], qquery, screened, rejected);
            }

            const double radius = threshold > 0 && alpha > 0
                ? -std::log(threshold) / alpha : std::numeric_limits<double>::infinity();

            for (const auto& seg : generation->ivf_segments[other]) {
                seg->probeSegment(probe, ivf_nprobes, radius, qquery, screened, rejected);
            }

            for (const auto& seg : generation->hnsw_segments[other]) {
                seg->rangeSearch(probe, hnsw_ef_search, qquery, screened, rejected);
            }

            if (screened) {
                Metric::record(Metric::VSGlobalBoundChecks, 0, screened);
                Metric::record(Metric::VSGlobalBoundRejects, 0, rejected);
            }

            for (const auto& list : generation->sides[other]) {
                if (list.min_time > hi || list.max_time < lo) {
                    continue;
                }
                if (!list.centroid || !std::isfinite(radius)) {
                    for (const auto& posting : list.postings) {
                        probe.verify(posting.entry);
                    }
                    continue;
                }
                const double to_center = fastL2Distance(record->data_, list.centroid->data_, probe.engine);
                if (!std::isfinite(to_center) || !std::isfinite(list.postings.back().distance)) {
                    for (const auto& posting : list.postings) {
                        probe.verify(posting.entry);
                    }
                    continue;
                }
                const double margin = (to_center + list.postings.back().distance + radius + 1.0) * 1e-4;
                const double begin = to_center - radius - margin;
                const double end = to_center + radius + margin;
                auto it = std::lower_bound(list.postings.begin(), list.postings.end(), begin,
                    [](const Posting& p, double d) { return p.distance < d; });
                for (; it != list.postings.end() && it->distance <= end; ++it) {
                    probe.verify(it->entry);
                }
            }
        }
        Metric::record(Metric::VSGlobalComparisons, 0, probe.comparisons);
        probe.comparisons = 0;
        {
            Metric::Timer local(Metric::LocalQuery);
            if (local_type == VSJoinIndexType::BRUTEFORCE) {
                std::vector<BlockView> view;
                {
                    Metric::Timer timer(Metric::StateSnapshot);
                    snapshot(other, cut, lo, hi, view);
                }
                probe.scan(view, cut);
            } else if (local_type == VSJoinIndexType::IVF) {
                local_ivf[other]->query(probe, cut);
            } else {
                local_hnsw[other]->rangeSearch(probe, cut);
            }
        }
        Metric::record(Metric::VSLocalComparisons, 0, probe.comparisons);
        return std::move(probe.matches);
    }

    std::vector<List> buildLists(std::vector<Entry> records) const {
        if (records.empty()) {
            return {};
        }
        std::vector<List> result;
        if (lists == 1) {
            result.emplace_back();
            for (auto& entry : records) {
                result.front().add(std::move(entry), 0);
            }
            return result;
        }
        std::sort(records.begin(), records.end(),
                  [](const Entry& a, const Entry& b) { return a.sequence < b.sequence; });
        const size_t count = std::min(static_cast<size_t>(lists), records.size());
        result.resize(count);
        for (size_t i = 0; i < count; ++i) {
            result[i].centroid = records[i * records.size() / count].record;
        }
        ComputeEngine engine;
        for (auto& item : records) {
            size_t closest = 0;
            double best = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < count; ++i) {
                double d = fastL2Distance(item.record->data_, result[i].centroid->data_, engine);
                if (d < best) {
                    best = d;
                    closest = i;
                }
            }
            result[closest].add(std::move(item), best);
        }
        std::erase_if(result, [](const List& list) { return list.postings.empty(); });
        for (auto& list : result) {
            std::sort(list.postings.begin(), list.postings.end(),
                      [](const Posting& a, const Posting& b) { return a.distance < b.distance; });
        }
        return result;
    }

    // Asynchronous L2 Compactor: grabs pending L1 ranges under a microsecond lock,
    // builds immutable FrozenIvfSegment / FrozenHnswSegment completely lock-free
    // (parallel across both sides), then atomically splices into the latest Generation.

    // Cost-Based Adaptive L1/L2 Index Policy (derived from Kunpeng-920 empirical crossover laws):
    //   Regime 1 (live_global_rows < 2048): Keep L1 PDX-BF (0 compaction overhead, 100% Exact, 267-331K/s).
    //   Regime 2 (live_global_rows >= 16384 && window_lifetime_ms >= 4 * hnsw_build_ms):
    //       Upgrade L2 to lock-free CSR FrozenHnswSegment (amortizes graph build on long-lived windows).
    //   Regime 3 (live_global_rows >= 2048):
    //       Compact L1 into lock-free FrozenIvfSegment (2-iter NEON k-means + PDX + triangle pruning),
    //       auto-tuning nlist = clamp(round(sqrt(N)), 16, 64) and nprobes = max(4, nlist/4).
    enum class AdaptiveChoice { KEEP_L1_PDX, COMPACT_IVF_PDX, COMPACT_HNSW };

    size_t adaptiveIvfCutoff() const {
        // Dimension-aware L1 working-set budget (~262K floats = 1 MB Float32 / 256 KB int8 PDX):
        //   d=128 -> 2048, d=384 -> 682, d=768 -> 384, d=1536 -> 384.
        return std::clamp<size_t>(262144 / std::max<size_t>(1, vector_dim), 384, 2048);
    }

    size_t adaptiveCompactMin() const {
        const size_t cutoff = adaptiveIvfCutoff();
        return std::min<size_t>(compact_threshold, std::max<size_t>(256, cutoff / 2));
    }

    AdaptiveChoice decideAdaptiveL2(size_t live_global_rows, size_t pending_l1_rows) const {
        const size_t min_batch = adaptiveCompactMin();
        if (pending_l1_rows < min_batch) {
            return AdaptiveChoice::KEEP_L1_PDX;
        }
        // Small working-set exact optimum: stay in L1 PDX+SIMD
        const size_t ivf_window_cutoff = adaptiveIvfCutoff();
        if (live_global_rows < ivf_window_cutoff) {
            return AdaptiveChoice::KEEP_L1_PDX;
        }
        // Check build-rate vs window-lifetime asymmetry for HNSW eligibility on ultra-large static windows
        const double rate_rps = ewma_arrival_rps.load(std::memory_order_relaxed);
        const double hnsw_ms = ewma_hnsw_build_ms.load(std::memory_order_relaxed);
        const double est_lifetime_ms = (rate_rps > 1.0)
            ? (static_cast<double>(live_global_rows) / rate_rps) * 1000.0
            : 0.0;
        if (live_global_rows >= 65536 && est_lifetime_ms >= 8.0 * hnsw_ms) {
            return AdaptiveChoice::COMPACT_HNSW;
        }
        return AdaptiveChoice::COMPACT_IVF_PDX;
    }

    static size_t countLiveGlobalRows(const Generation* gen, size_t side, int64_t lo) {
        if (!gen) return 0;
        size_t total = 0;
        for (const auto& r : gen->ranges[side]) {
            if (r->max_time >= lo) total += r->entries.size();
        }
        for (const auto& s : gen->ivf_segments[side]) {
            if (s->max_time >= lo) total += s->total_records;
        }
        for (const auto& s : gen->hnsw_segments[side]) {
            if (s->max_time >= lo) total += s->entries.size();
        }
        return total;
    }

    bool runAsyncL2CompactionOnce() {
        std::array<std::vector<std::shared_ptr<const FrozenRange>>, 2> to_compact;
        std::array<int64_t, 2> lower{
            lowerBound(watermarks[1].load(), window), lowerBound(watermarks[0].load(), window)};
        std::array<AdaptiveChoice, 2> side_choice{AdaptiveChoice::KEEP_L1_PDX, AdaptiveChoice::KEEP_L1_PDX};
        bool any = false;
        {
            std::lock_guard build_lock(build_mutex);
            const Generation* cur = global_ebr.currentUnsafe();
            if (!cur) {
                return false;
            }
            for (size_t side = 0; side < 2; ++side) {
                size_t rows = 0;
                for (const auto& r : cur->ranges[side]) {
                    if (r->max_time >= lower[side]) {
                        rows += r->entries.size();
                    }
                }
                bool should_compact = (rows >= compact_threshold);
                if (layout == VSJoinGlobalLayout::ADAPTIVE) {
                    const size_t live_rows = countLiveGlobalRows(cur, side, lower[side]);
                    side_choice[side] = decideAdaptiveL2(live_rows, rows);
                    should_compact = (side_choice[side] != AdaptiveChoice::KEEP_L1_PDX);
                } else {
                    side_choice[side] = (global_type == VSJoinIndexType::IVF)
                        ? AdaptiveChoice::COMPACT_IVF_PDX
                        : AdaptiveChoice::COMPACT_HNSW;
                }
                if (should_compact) {
                    const size_t target_batch = (layout == VSJoinGlobalLayout::ADAPTIVE)
                        ? std::max<size_t>(adaptiveCompactMin(), std::min<size_t>(rows, 4096))
                        : compact_threshold;
                    size_t taken = 0;
                    for (const auto& r : cur->ranges[side]) {
                        if (r->max_time >= lower[side]) {
                            to_compact[side].push_back(r);
                            taken += r->entries.size();
                            if (taken >= target_batch) {
                                break;
                            }
                        }
                    }
                    if (!to_compact[side].empty()) {
                        any = true;
                    }
                }
            }
        }
        if (!any) {
            return false;
        }

        // Build L2 segments completely outside build_mutex (side 0 and side 1 in parallel!)
        const bool use_quant = (layout == VSJoinGlobalLayout::QUANTIZED || layout == VSJoinGlobalLayout::ADAPTIVE);
        std::array<std::shared_ptr<const FrozenIvfSegment>, 2> new_ivf;
        std::array<std::shared_ptr<const FrozenHnswSegment>, 2> new_hnsw;
        {
            Metric::Timer timer(Metric::RebuildBuild);
            auto buildSide = [&](size_t side) {
                if (to_compact[side].empty()) return;
                std::vector<Entry> merged;
                for (const auto& r : to_compact[side]) {
                    for (const auto& e : r->entries) {
                        if (e.record->timestamp_ >= lower[side]) {
                            merged.push_back(e);
                        }
                    }
                }
                if (merged.empty()) return;
                const auto t0 = Metric::now();
                if (side_choice[side] == AdaptiveChoice::COMPACT_IVF_PDX) {
                    size_t target_k = static_cast<size_t>(lists);
                    size_t tuned_nprobes = 0;
                    if (layout == VSJoinGlobalLayout::ADAPTIVE) {
                        target_k = std::clamp<size_t>(
                            static_cast<size_t>(std::lround(std::sqrt(static_cast<double>(merged.size())))),
                            16, 128);
                        tuned_nprobes = std::max<size_t>(4, target_k / 4);
                    }
                    auto seg = std::make_shared<FrozenIvfSegment>(std::move(merged), target_k, use_quant);
                    if (tuned_nprobes > 0) {
                        seg->auto_nprobes = tuned_nprobes;
                    }
                    new_ivf[side] = std::move(seg);
                } else {
                    new_hnsw[side] = std::make_shared<FrozenHnswSegment>(
                        std::move(merged), hnsw_m, hnsw_ef_construction, use_quant);
                    const double elapsed_ms = static_cast<double>(Metric::now() - t0) / 1e6;
                    const double prev = ewma_hnsw_build_ms.load(std::memory_order_relaxed);
                    ewma_hnsw_build_ms.store(0.5 * prev + 0.5 * elapsed_ms, std::memory_order_relaxed);
                }
            };
            if (!to_compact[0].empty() && !to_compact[1].empty()) {
                auto f1 = std::async(std::launch::async, [&] { buildSide(1); });
                buildSide(0);
                f1.get();
            } else {
                buildSide(0);
                buildSide(1);
            }
        }

        // Atomically splice newly built L2 segments into the latest Generation
        {
            std::lock_guard build_lock(build_mutex);
            Metric::Timer timer(Metric::RebuildPublish);
            const Generation* latest = global_ebr.currentUnsafe();
            if (!latest) {
                return false;
            }
            const std::array<int64_t, 2> cur_lower{
                lowerBound(watermarks[1].load(), window), lowerBound(watermarks[0].load(), window)};
            auto next = std::make_unique<Generation>();
            next->cut = latest->cut;
            next->sides = latest->sides;
            for (size_t side = 0; side < 2; ++side) {
                std::unordered_set<uint64_t> replaced_ids;
                for (const auto& r : to_compact[side]) {
                    replaced_ids.insert(r->range_id);
                }
                for (const auto& r : latest->ranges[side]) {
                    if (r->max_time >= cur_lower[side] && replaced_ids.find(r->range_id) == replaced_ids.end()) {
                        next->ranges[side].push_back(r);
                    }
                }
                for (const auto& seg : latest->ivf_segments[side]) {
                    if (seg->max_time >= cur_lower[side]) {
                        next->ivf_segments[side].push_back(seg);
                    }
                }
                for (const auto& seg : latest->hnsw_segments[side]) {
                    if (seg->max_time >= cur_lower[side]) {
                        next->hnsw_segments[side].push_back(seg);
                    }
                }
                if (new_ivf[side] && new_ivf[side]->max_time >= cur_lower[side]) {
                    next->ivf_segments[side].push_back(std::move(new_ivf[side]));
                    Metric::record(Metric::VSGlobalFrozenRanges, 0);
                }
                if (new_hnsw[side] && new_hnsw[side]->max_time >= cur_lower[side]) {
                    next->hnsw_segments[side].push_back(std::move(new_hnsw[side]));
                    Metric::record(Metric::VSGlobalFrozenRanges, 0);
                }
            }
            global_ebr.publish(std::move(next));
        }
        return true;
    }

    bool rebuild() {
        bool trigger_async_compact = false;
        {
            std::lock_guard build_lock(build_mutex);
            auto next = std::make_unique<Generation>();
            next->cut = next_sequence.load();
            const auto expiry = expiry_version.load();
            if (next->cut == published_cut.load() && expiry == built_expiry) {
                global_ebr.reclaim();
                return false;
            }
            const Generation* previous = layout == VSJoinGlobalLayout::REBUILD ? nullptr : global_ebr.currentUnsafe();
            const auto first = previous ? previous->cut : 0;
            const std::array<int64_t, 2> lower{
                lowerBound(watermarks[1].load(), window), lowerBound(watermarks[0].load(), window)};
            std::array<std::vector<Entry>, 2> records;
            {
                Metric::Timer timer(Metric::RebuildSnapshot);
                for (size_t side = 0; side < 2; ++side) {
                    const auto lo = lower[side];
                    if (local_type == VSJoinIndexType::BRUTEFORCE) {
                        std::vector<BlockView> view;
                        snapshot(side, first, lo, kMaxTime, view);
                        for (const auto& entry : view) {
                            for (size_t i = 0; i < entry.size; ++i) {
                                const auto& item = entry.block->entries[i];
                                if (item.sequence >= first && item.sequence < next->cut && item.record->timestamp_ >= lo) {
                                    records[side].push_back(item);
                                }
                            }
                        }
                    } else if (local_type == VSJoinIndexType::IVF) {
                        local_ivf[side]->snapshot(first, next->cut, lo, records[side]);
                    } else {
                        local_hnsw[side]->collectRange(first, next->cut, lo, records[side]);
                    }
                }
            }
            {
                Metric::Timer timer(Metric::RebuildBuild);
                const bool use_quant = (layout == VSJoinGlobalLayout::QUANTIZED || layout == VSJoinGlobalLayout::ADAPTIVE);
                const bool pack_l1 = use_quant || (global_type != VSJoinIndexType::BRUTEFORCE);
                // Update EWMA per-side arrival rate for ADAPTIVE build-rate vs lifetime cost model
                const uint64_t now_ns = Metric::now();
                if (last_rate_ns > 0 && now_ns > last_rate_ns && next->cut > last_rate_seq) {
                    const double dt_s = static_cast<double>(now_ns - last_rate_ns) / 1e9;
                    const double inst_rps = static_cast<double>(next->cut - last_rate_seq) * 0.5 / std::max(dt_s, 1e-4);
                    const double prev = ewma_arrival_rps.load(std::memory_order_relaxed);
                    ewma_arrival_rps.store(prev > 0.0 ? (0.7 * prev + 0.3 * inst_rps) : inst_rps, std::memory_order_relaxed);
                }
                last_rate_ns = now_ns;
                last_rate_seq = next->cut;
                for (size_t side = 0; side < 2; ++side) {
                    Metric::record(Metric::VSGlobalBuildRecords, 0, records[side].size());
                    if (layout == VSJoinGlobalLayout::REBUILD) {
                        if (global_type == VSJoinIndexType::HNSW) {
                            if (!records[side].empty()) {
                                next->hnsw_segments[side].push_back(std::make_shared<FrozenHnswSegment>(
                                    std::move(records[side]), hnsw_m, hnsw_ef_construction, false));
                                Metric::record(Metric::VSGlobalFrozenRanges, 0);
                            }
                        } else {
                            next->sides[side] = buildLists(std::move(records[side]));
                        }
                        continue;
                    }

                    auto& ranges = next->ranges[side];
                    auto& ivf_segs = next->ivf_segments[side];
                    auto& hnsw_segs = next->hnsw_segments[side];
                    if (previous) {
                        for (const auto& range : previous->ranges[side]) {
                            if (range->max_time >= lower[side]) {
                                ranges.push_back(range);
                            }
                        }
                        for (const auto& seg : previous->ivf_segments[side]) {
                            if (seg->max_time >= lower[side]) {
                                ivf_segs.push_back(seg);
                            }
                        }
                        for (const auto& seg : previous->hnsw_segments[side]) {
                            if (seg->max_time >= lower[side]) {
                                hnsw_segs.push_back(seg);
                            }
                        }
                    }

                    if ((global_type == VSJoinIndexType::BRUTEFORCE && layout != VSJoinGlobalLayout::ADAPTIVE) ||
                        async_l2_compaction) {
                        // Fast non-blocking L1 seal! Advances published_cut in <0.2ms.
                        if (!records[side].empty()) {
                            ranges.push_back(std::make_shared<FrozenRange>(
                                ++next_range_id, std::move(records[side]), pack_l1));
                            Metric::record(Metric::VSGlobalFrozenRanges, 0);
                        }
                        if (async_l2_compaction) {
                            size_t pending = 0;
                            for (const auto& r : ranges) pending += r->entries.size();
                            if (layout == VSJoinGlobalLayout::ADAPTIVE) {
                                size_t live = pending;
                                for (const auto& s : ivf_segs) live += s->total_records;
                                for (const auto& s : hnsw_segs) live += s->entries.size();
                                if (decideAdaptiveL2(live, pending) != AdaptiveChoice::KEEP_L1_PDX) {
                                    trigger_async_compact = true;
                                }
                            } else if (pending >= compact_threshold) {
                                trigger_async_compact = true;
                            }
                        }
                        continue;
                    }

                    // Synchronous L1 -> L2 compaction (when interval == 0, e.g., unit tests / manual prebuild)
                    size_t pending_rows = records[side].size();
                    for (const auto& r : ranges) {
                        pending_rows += r->entries.size();
                    }
                    if (pending_rows >= compact_threshold) {
                        std::vector<Entry> merged;
                        merged.reserve(pending_rows);
                        for (const auto& r : ranges) {
                            for (const auto& e : r->entries) {
                                if (e.record->timestamp_ >= lower[side]) {
                                    merged.push_back(e);
                                }
                            }
                        }
                        for (auto& e : records[side]) {
                            merged.push_back(std::move(e));
                        }
                        ranges.clear();
                        if (!merged.empty()) {
                            if (global_type == VSJoinIndexType::IVF || layout == VSJoinGlobalLayout::ADAPTIVE) {
                                ivf_segs.push_back(std::make_shared<FrozenIvfSegment>(
                                    std::move(merged), static_cast<size_t>(lists), use_quant));
                            } else {
                                hnsw_segs.push_back(std::make_shared<FrozenHnswSegment>(
                                    std::move(merged), hnsw_m, hnsw_ef_construction, use_quant));
                            }
                            Metric::record(Metric::VSGlobalFrozenRanges, 0);
                        }
                    } else if (!records[side].empty()) {
                        ranges.push_back(std::make_shared<FrozenRange>(
                            ++next_range_id, std::move(records[side]), pack_l1));
                        Metric::record(Metric::VSGlobalFrozenRanges, 0);
                    }
                }
            }
            {
                Metric::Timer timer(Metric::RebuildPublish);
                published_cut.store(next->cut);
                global_ebr.publish(std::move(next));
                built_expiry = expiry;
            }
        }
        if (trigger_async_compact) {
            compact_requested.store(true, std::memory_order_release);
            compact_wake.notify_one();
        }
        return true;
    }

    void advanceWatermarks(int64_t left, int64_t right) {
        Metric::Timer timer(Metric::WindowExpire);
        std::lock_guard lock(watermark_mutex);
        if (left < watermarks[0].load() || right < watermarks[1].load()) {
            throw std::invalid_argument("VSJoin watermarks must be monotonic");
        }
        if (left == watermarks[0].load() && right == watermarks[1].load()) {
            return;
        }
        watermarks[0].store(left);
        watermarks[1].store(right);
        const std::array<int64_t, 2> expiry{lowerBound(right, window), lowerBound(left, window)};
        uint64_t removed = 0;
        if (local_type == VSJoinIndexType::BRUTEFORCE) {
            for (size_t i = 0; i < shard_count; ++i) {
                auto& shard = shards[i];
                std::lock_guard shard_lock(shard.mutex);
                removed += expireBlocks(shard.blocks, expiry[i % 2]);
            }
        } else if (local_type == VSJoinIndexType::IVF) {
            for (size_t s = 0; s < 2; ++s) {
                removed += local_ivf[s]->expire(expiry[s]);
            }
        } else {
            for (size_t s = 0; s < 2; ++s) {
                removed += local_hnsw[s]->expire(expiry[s]);
            }
        }
        Metric::record(Metric::VSEvicted, 0, removed);
        expiry_version.fetch_add(1);
    }

    const size_t shard_count;
    const std::unique_ptr<Shard[]> shards;
    const int64_t window;
    const size_t vector_dim;
    const double threshold, alpha;
    const VSJoinIndexType local_type;
    const VSJoinIndexType global_type;
    std::array<std::unique_ptr<OnlineLocalIVF>, 2> local_ivf;
    std::array<std::unique_ptr<ConcurrentRangeHNSW>, 2> local_hnsw;
    const int lists;
    const size_t ivf_nprobes;
    const int hnsw_m;
    const int hnsw_ef_construction;
    const int hnsw_ef_search;
    const VSJoinGlobalLayout layout;
    const size_t rebuild_threshold;
    const size_t compact_threshold;
    const bool async_l2_compaction;
    const std::chrono::milliseconds interval;
    std::atomic<uint64_t> next_sequence{0}, published_cut{0}, expiry_version{0};
    std::atomic<bool> compact_requested{false};
    GenerationEBR global_ebr;
    std::array<std::atomic<int64_t>, 2> watermarks;
    std::mutex watermark_mutex, build_mutex, wake_mutex, compact_wake_mutex;
    std::condition_variable_any wake, compact_wake;
    uint64_t built_expiry = 0;
    uint64_t next_range_id = 0;
    uint64_t last_rate_ns = 0;
    uint64_t last_rate_seq = 0;
    std::atomic<double> ewma_arrival_rps{0.0};
    std::atomic<double> ewma_hnsw_build_ms{450.0};
    // Destroyed first in reverse declaration order: stop rebuilder & compactor before fields die.
    std::jthread compactor;
    std::jthread rebuilder;
};

VSJoinLayeredWindow::VSJoinLayeredWindow(const JoinStrategyConfig& config, size_t owners, int64_t window_ms)
    : impl_(std::make_unique<Impl>(config, owners, window_ms)) {}

VSJoinLayeredWindow::~VSJoinLayeredWindow() = default;

size_t VSJoinLayeredWindow::localOwners() const {
    return impl_->shard_count / 2;
}

VSJoinLayeredWindow::Matches VSJoinLayeredWindow::insertAndProbe(Record record, size_t side, size_t owner) {
    return impl_->insertAndProbe(std::move(record), side, owner);
}

void VSJoinLayeredWindow::advanceWatermarks(int64_t left, int64_t right) {
    impl_->advanceWatermarks(left, right);
}

bool VSJoinLayeredWindow::rebuild() {
    return impl_->rebuild();
}

}  // namespace sageFlow
