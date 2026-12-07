#include "operator/join_operator_methods/vsjoin_components/layered_window.h"

#include "operator/join_operator_methods/concurrent_range_hnsw.h"
#include "operator/join_operator_methods/join_record_blocks.h"
#include "operator/join_operator_methods/vsjoin_components/quantized_range.h"
#include "utils/logger.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <thread>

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
    FrozenRange(std::vector<Entry> records, bool pack) : entries(std::move(records)) {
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
};

// Lock-free Epoch-Based Reclamation (EBR) for immutable Generation publication.
// Replaces libstdc++'s spinlock-backed std::atomic<std::shared_ptr<const Generation>>
// on ARM64 with wait-free per-thread padded reader slots and deferred reclamation.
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
                // Overflow fallback (only if >256 distinct concurrent threads)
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

    // Must be called under build_mutex (single publisher).
    const Generation* currentUnsafe() const {
        return current_.load(std::memory_order_acquire);
    }

    // Must be called under build_mutex (single publisher).
    void publish(std::unique_ptr<Generation> next) {
        const Generation* raw_next = next.release();
        const Generation* old = current_.exchange(raw_next, std::memory_order_seq_cst);
        const uint64_t retired_epoch = global_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (old != nullptr) {
            retired_.push_back({old, retired_epoch});
        }
        reclaim();
    }

    // Must be called under build_mutex.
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
        // Hash thread id to spread starting probe and avoid slot-0 contention.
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
          window(width), threshold(config.similarity_threshold), alpha(config.similarity_alpha),
          local_type(config.vsjoin_local_index_type),
          lists(config.vsjoin_global_index_type == VSJoinIndexType::IVF ? config.ivf_nlist : 1),
          layout(config.vsjoin_global_layout),
          rebuild_threshold(config.vsjoin_rebuild_threshold),
          interval(config.vsjoin_rebuild_interval_ms) {
        if (!owners || width < 0 ||
            config.vsjoin_global_index_type == VSJoinIndexType::HNSW || lists < 1 || !rebuild_threshold) {
            throw std::invalid_argument("VSJoin Global HNSW not yet enabled in Stage 4a");
        }
        if (layout != VSJoinGlobalLayout::REBUILD &&
            config.vsjoin_global_index_type != VSJoinIndexType::BRUTEFORCE) {
            throw std::invalid_argument("sealed Global layouts require the flat BF index type");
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
            // Publish the sequence while holding this shard's mutex. A reader with
            // a greater sequence must take the same mutex before taking its view.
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

    void scanFrozen(Probe& probe, const std::vector<std::shared_ptr<const FrozenRange>>& ranges) const {
        QuantizedQuery query{probe.record.data_, probe.reject_above, {}, std::numeric_limits<int>::min(), false, 0, 0};
        uint64_t screened = 0, rejected = 0;
        constexpr size_t kBlockRows = QuantizedRange::kBlockRows;
        constexpr size_t kTileDims = QuantizedRange::kTileDims;

        for (const auto& range : ranges) {
            if (range->min_time > probe.hi || range->max_time < probe.lo) {
                continue;
            }
            const bool packed = query.prepare(range->quantized);
            if (!packed) {
                for (const auto& item : range->entries) {
                    probe.verify(item);
                }
                continue;
            }
            const size_t n = range->entries.size();
            const size_t dim = static_cast<size_t>(range->quantized.dimensions);
            const size_t ntiles = range->quantized.numTiles();
            const int8_t* tiled_base = range->quantized.tiled_codes.data();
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
                        const auto& item = range->entries[base + r];
                        const auto ts = range->times[base + r];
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
                    const auto& item = range->entries[base + r];
                    const auto ts = range->times[base + r];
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
                    probe.verify(range->entries[base + r]);
                }

                if (n >= 64 && range_screened >= 24 && range_rejected * 4 < range_screened) {
                    bypass_quant = true;
                }
                block_offset += block_bytes;
            }
        }
        if (screened) {
            Metric::record(Metric::VSGlobalBoundChecks, 0, screened);
            Metric::record(Metric::VSGlobalBoundRejects, 0, rejected);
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
            scanFrozen(probe, generation->ranges[other]);
            const double radius = threshold > 0 && alpha > 0
                ? -std::log(threshold) / alpha : std::numeric_limits<double>::infinity();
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
                // Allow for rounding in SIMD distances. The score is verified
                // with the same kernel that is used by the Local scan.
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
        // Choose seeds in sequence order so sharding does not bias sampling
        // toward a single owner. Each list is a radial index around its seed.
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

    bool rebuild() {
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
            for (size_t side = 0; side < 2; ++side) {
                Metric::record(Metric::VSGlobalBuildRecords, 0, records[side].size());
                if (layout == VSJoinGlobalLayout::REBUILD) {
                    next->sides[side] = buildLists(std::move(records[side]));
                    continue;
                }
                auto& ranges = next->ranges[side];
                if (previous) {
                    for (const auto& range : previous->ranges[side]) {
                        if (range->max_time >= lower[side]) {
                            ranges.push_back(range);
                        }
                    }
                }
                if (!records[side].empty()) {
                    ranges.push_back(std::make_shared<FrozenRange>(std::move(records[side]),
                        layout == VSJoinGlobalLayout::QUANTIZED));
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
    const double threshold, alpha;
    const VSJoinIndexType local_type;
    std::array<std::unique_ptr<OnlineLocalIVF>, 2> local_ivf;
    std::array<std::unique_ptr<ConcurrentRangeHNSW>, 2> local_hnsw;
    const int lists;
    const VSJoinGlobalLayout layout;
    const size_t rebuild_threshold;
    const std::chrono::milliseconds interval;
    std::atomic<uint64_t> next_sequence{0}, published_cut{0}, expiry_version{0};
    GenerationEBR global_ebr;
    std::array<std::atomic<int64_t>, 2> watermarks;
    std::mutex watermark_mutex, build_mutex, wake_mutex;
    std::condition_variable_any wake;
    uint64_t built_expiry = 0;
    // Destroyed first. Stop-token wakes the wait, then joins before fields die.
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
