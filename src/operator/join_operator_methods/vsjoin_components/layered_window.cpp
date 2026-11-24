#include "operator/join_operator_methods/vsjoin_components/layered_window.h"

#include "compute_engine/compute_engine.h"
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
#include <thread>

namespace sageFlow {
namespace {
using Metric = NativeJoinBreakdown;
constexpr auto kMinTime = std::numeric_limits<int64_t>::min();
constexpr auto kMaxTime = std::numeric_limits<int64_t>::max();

int64_t lowerBound(int64_t timestamp, int64_t width) {
    return timestamp < kMinTime + width ? kMinTime : timestamp - width;
}

int64_t upperBound(int64_t timestamp, int64_t width) {
    return timestamp > kMaxTime - width ? kMaxTime : timestamp + width;
}

struct Entry {
    VSJoinLayeredWindow::Record record;
    uint64_t sequence = 0;
};

constexpr size_t kBlockSize = 64;
struct Block {
    std::array<Entry, kBlockSize> entries;
    size_t size = 0;
    int64_t min_time = kMaxTime;
    int64_t max_time = kMinTime;
};

struct BlockView {
    std::shared_ptr<const Block> block;
    size_t size;
};

struct alignas(64) Shard {
    std::mutex mutex;
    std::deque<std::shared_ptr<Block>> blocks;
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

struct Generation {
    uint64_t cut = 0;  // Exclusive: all admitted sequence numbers below cut were considered.
    std::array<std::vector<List>, 2> sides;
};

}  // namespace

struct VSJoinLayeredWindow::Impl {
    Impl(const JoinStrategyConfig& config, size_t owners, int64_t width)
        : shard_count(owners * 2), shards(std::make_unique<Shard[]>(shard_count)),
          block_limit(std::max<size_t>(8, kBlockSize / std::max<size_t>(1, owners))),
          window(width), threshold(config.similarity_threshold), alpha(config.similarity_alpha),
          lists(config.vsjoin_global_index_type == VSJoinIndexType::IVF ? config.ivf_nlist : 1),
          rebuild_threshold(config.vsjoin_rebuild_threshold),
          interval(config.vsjoin_rebuild_interval_ms) {
        if (!owners || width < 0 ||
            config.vsjoin_local_index_type != VSJoinIndexType::BRUTEFORCE ||
            config.vsjoin_global_index_type == VSJoinIndexType::HNSW || lists < 1 || !rebuild_threshold) {
            throw std::invalid_argument("VSJoin supports Local BF and Global BF or IVF");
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
        auto& shard = shards[2 * owner + side];
        Metric::Timer index(Metric::IndexInsert);
        std::lock_guard lock(shard.mutex);
        if (record->timestamp_ < watermarks[side].load()) {
            throw std::invalid_argument("VSJoin input is older than its completed watermark");
        }
        if (shard.blocks.empty() || shard.blocks.back()->size == block_limit) {
            shard.blocks.push_back(std::make_shared<Block>());
        }
        auto& block = *shard.blocks.back();
        // Publish the sequence while holding this shard's mutex. A reader with
        // a greater sequence must take the same mutex before taking its view.
        const auto sequence = next_sequence.fetch_add(1);
        block.entries[block.size++] = Entry{record, sequence};
        block.min_time = std::min(block.min_time, record->timestamp_);
        block.max_time = std::max(block.max_time, record->timestamp_);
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
            for (auto it = shard.blocks.rbegin(); it != shard.blocks.rend(); ++it) {
                const auto& block = *it;
                if (block->entries[block->size - 1].sequence < cut) {
                    break;
                }
                if (block->min_time <= hi && block->max_time >= lo) {
                    view.push_back({block, block->size});
                }
            }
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
        const auto generation = global.load();
        const auto cut = generation ? generation->cut : 0;
        Matches matches;
        uint64_t comparisons = 0;
        ComputeEngine engine;
        auto verify = [&](const Entry& e) {
            const auto ts = e.record->timestamp_;
            if (e.sequence >= sequence || ts < lo || ts > hi) {
                return;
            }
            ++comparisons;
            if (engine.Similarity(record->data_, e.record->data_, alpha) >= threshold) {
                matches.push_back(e.record);
            }
        };

        Metric::Timer query(Metric::CandidateFetch);
        if (generation) {
            Metric::Timer timer(Metric::GlobalQuery);
            const double radius = threshold > 0 && alpha > 0
                ? -std::log(threshold) / alpha : std::numeric_limits<double>::infinity();
            for (const auto& list : generation->sides[other]) {
                if (list.min_time > hi || list.max_time < lo) {
                    continue;
                }
                if (!list.centroid || !std::isfinite(radius)) {
                    for (const auto& posting : list.postings) {
                        verify(posting.entry);
                    }
                    continue;
                }
                const double to_center = engine.EuclideanDistance(record->data_, list.centroid->data_);
                if (!std::isfinite(to_center) || !std::isfinite(list.postings.back().distance)) {
                    for (const auto& posting : list.postings) {
                        verify(posting.entry);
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
                    verify(it->entry);
                }
            }
        }
        Metric::record(Metric::VSGlobalComparisons, 0, comparisons);
        comparisons = 0;
        {
            Metric::Timer local(Metric::LocalQuery);
            std::vector<BlockView> view;
            {
                Metric::Timer timer(Metric::StateSnapshot);
                snapshot(other, cut, lo, hi, view);
            }
            for (const auto& entry : view) {
                for (size_t i = 0; i < entry.size; ++i) {
                    const auto& item = entry.block->entries[i];
                    if (item.sequence >= cut) {
                        verify(item);
                    }
                }
            }
        }
        Metric::record(Metric::VSLocalComparisons, 0, comparisons);
        return matches;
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
                double d = engine.EuclideanDistance(item.record->data_, result[i].centroid->data_);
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
        auto next = std::make_shared<Generation>();
        next->cut = next_sequence.load();
        const auto expiry = expiry_version.load();
        if (next->cut == published_cut.load() && expiry == built_expiry) {
            return false;
        }
        std::array<std::vector<Entry>, 2> records;
        {
            Metric::Timer timer(Metric::RebuildSnapshot);
            for (size_t side = 0; side < 2; ++side) {
                const auto lo = lowerBound(watermarks[1 - side].load(), window);
                std::vector<BlockView> view;
                snapshot(side, 0, lo, kMaxTime, view);
                for (const auto& entry : view) {
                    for (size_t i = 0; i < entry.size; ++i) {
                        const auto& item = entry.block->entries[i];
                        if (item.sequence < next->cut && item.record->timestamp_ >= lo) {
                            records[side].push_back(item);
                        }
                    }
                }
            }
        }
        {
            Metric::Timer timer(Metric::RebuildBuild);
            for (size_t side = 0; side < 2; ++side) {
                next->sides[side] = buildLists(std::move(records[side]));
            }
        }
        {
            Metric::Timer timer(Metric::RebuildPublish);
            published_cut.store(next->cut);
            global.store(std::move(next));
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
        for (size_t i = 0; i < shard_count; ++i) {
            auto& shard = shards[i];
            std::lock_guard shard_lock(shard.mutex);
            std::erase_if(shard.blocks, [&](const auto& block) {
                if (block->max_time >= expiry[i % 2]) {
                    return false;
                }
                removed += block->size;
                return true;
            });
        }
        Metric::record(Metric::VSEvicted, 0, removed);
        expiry_version.fetch_add(1);
    }

    const size_t shard_count;
    const std::unique_ptr<Shard[]> shards;
    const size_t block_limit;
    const int64_t window;
    const double threshold, alpha;
    const int lists;
    const size_t rebuild_threshold;
    const std::chrono::milliseconds interval;
    std::atomic<uint64_t> next_sequence{0}, published_cut{0}, expiry_version{0};
    std::atomic<std::shared_ptr<const Generation>> global;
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
