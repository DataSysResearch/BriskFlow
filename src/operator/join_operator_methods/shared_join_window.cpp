#include "operator/join_operator_methods/shared_join_window.h"

#include "operator/join_operator_methods/join_record_blocks.h"
#include "utils/metrics/native_join_breakdown.h"

#include <cmath>
#include <mutex>
#include <numeric>

namespace sageFlow {
namespace {
using namespace join_detail;
using Metric = NativeJoinBreakdown;
using Centroids = std::vector<Record>;

struct Side {
    std::mutex mutex;
    std::shared_ptr<const Centroids> centers;
    std::vector<BlockList> lists{1};
    size_t admissions = 0;
};

struct Choice {
    std::shared_ptr<const Centroids> centers;
    std::vector<size_t> lists;
};

Choice nearest(Side& side, const VectorRecord& record, size_t limit) {
    std::shared_ptr<const Centroids> centers;
    {
        std::lock_guard lock(side.mutex);
        centers = side.centers;
    }
    if (!centers) {
        return {std::move(centers), {0}};
    }
    std::vector<size_t> ids(centers->size());
    std::iota(ids.begin(), ids.end(), 0);
    if (limit < ids.size()) {
        ComputeEngine engine;
        std::vector<double> distances;
        distances.reserve(ids.size());
        for (const auto& center : *centers) {
            auto d = engine.EuclideanDistance(center->data_, record.data_);
            distances.push_back(std::isnan(d) ? std::numeric_limits<double>::infinity() : d);
        }
        std::partial_sort(ids.begin(), ids.begin() + limit, ids.end(), [&](size_t a, size_t b) {
            return std::pair(distances[a], a) < std::pair(distances[b], b);
        });
        ids.resize(limit);
    }
    return {std::move(centers), std::move(ids)};
}

size_t nearestCenter(const Centroids& centers, const VectorRecord& record) {
    ComputeEngine engine;
    size_t best = 0;
    double distance = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < centers.size(); ++i) {
        const auto d = engine.EuclideanDistance(centers[i]->data_, record.data_);
        if (d < distance) {
            distance = d;
            best = i;
        }
    }
    return best;
}

}  // namespace

struct SharedJoinWindow::Impl {
    Impl(const JoinStrategyConfig& config, int64_t width)
        : window(width), threshold(config.similarity_threshold), alpha(config.similarity_alpha),
          ivf(config.algorithm == JoinAlgorithm::IVF),
          nlist(ivf ? config.ivf_nlist : 1), nprobes(ivf ? config.ivf_nprobes : 1) {
        if (width < 0 || nlist < 1 || nprobes < 1 || nprobes > nlist) {
            throw std::invalid_argument("invalid shared join window or IVF configuration");
        }
        for (auto& watermark : watermarks) {
            watermark.store(kMinTime);
        }
    }

    void trainIfReady(Side& side) {
        if (side.centers || side.admissions < nlist * 2) {
            return;
        }
        // Initial data is queryable through the untrained list. Replace that list
        // under the side lock once enough samples exist. Query views pin blocks.
        auto& initial = side.lists.front();
        std::vector<Entry> sample;
        for (const auto& block : initial) {
            for (size_t i = 0; i < block->size; ++i) {
                sample.push_back(block->entries[i]);
            }
        }
        if (sample.size() < nlist * 2) {
            return;
        }
        Metric::Timer timer(Metric::IvfRebuild);
        auto centers = std::make_shared<Centroids>();
        centers->reserve(nlist);
        for (size_t i = 0; i < nlist; ++i) {
            centers->push_back(sample[i * sample.size() / nlist].record);
        }
        std::vector<BlockList> trained(nlist);
        for (const auto& entry : sample) {
            const auto id = nearestCenter(*centers, *entry.record);
            appendEntry(writableBlock(trained[id]), entry);
        }
        side.lists = std::move(trained);
        side.centers = std::move(centers);
    }

    uint64_t append(const Record& record, size_t side_id) {
        Metric::Timer window_timer(Metric::WindowInsert);
        auto& side = sides[side_id];
        for (;;) {
            Choice choice;
            if (ivf) {
                choice = nearest(side, *record, 1);
            }
            const auto wait = Metric::level > 1 ? Metric::now() : 0;
            std::lock_guard lock(side.mutex);
            if (Metric::level > 1) {
                Metric::record(Metric::SharedWriteAcquire, Metric::now() - wait);
            }
            if (choice.centers != side.centers) {
                continue;
            }
            if (record->timestamp_ < watermarks[side_id].load()) {
                throw std::invalid_argument("shared join input is older than its completed watermark");
            }
            auto& block = writableBlock(side.lists[ivf ? choice.lists.front() : 0]);
            const auto sequence = next_sequence.fetch_add(1);
            appendEntry(block, {record, sequence});
            if (ivf) {
                ++side.admissions;
                trainIfReady(side);
            }
            return sequence;
        }
    }

    void snapshot(Side& side, const Probe& probe, std::vector<BlockView>& view) {
        Metric::Timer capture(Metric::StateSnapshot);
        for (;;) {
            Choice choice;
            if (ivf) {
                choice = nearest(side, probe.record, nprobes);
            }
            const auto wait = Metric::level > 1 ? Metric::now() : 0;
            std::lock_guard lock(side.mutex);
            if (Metric::level > 1) {
                Metric::record(Metric::SharedReadAcquire, Metric::now() - wait);
            }
            if (choice.centers != side.centers) {
                continue;
            }
            if (!ivf) {
                captureBlocks(side.lists.front(), 0, probe.lo, probe.hi, view);
                return;
            }
            Metric::record(Metric::SharedIVFProbedLists, 0, choice.lists.size());
            for (const auto id : choice.lists) {
                captureBlocks(side.lists[id], 0, probe.lo, probe.hi, view);
            }
            return;
        }
    }

    Matches insertAndProbe(Record record, size_t side) {
        if (side > 1) {
            throw std::out_of_range("invalid shared join side");
        }
        const auto sequence = append(record, side);
        Probe probe{*record, sequence, lowerBound(record->timestamp_, window),
                    upperBound(record->timestamp_, window), threshold, alpha, 0, {}, {}};
        Metric::Timer timer(Metric::CandidateFetch);
        std::vector<BlockView> view;
        snapshot(sides[1 - side], probe, view);
        probe.scan(view);
        Metric::record(Metric::SharedComparisons, 0, probe.comparisons);
        return std::move(probe.matches);
    }

    void advanceWatermarks(int64_t left, int64_t right) {
        Metric::Timer timer(Metric::WindowExpire);
        std::lock_guard lock(watermark_mutex);
        if (left < watermarks[0].load() || right < watermarks[1].load()) {
            throw std::invalid_argument("shared join watermarks must be monotonic");
        }
        watermarks[0].store(left);
        watermarks[1].store(right);
        const std::array<int64_t, 2> bounds{lowerBound(right, window), lowerBound(left, window)};
        size_t removed = 0;
        for (size_t i = 0; i < 2; ++i) {
            auto& side = sides[i];
            std::lock_guard side_lock(side.mutex);
            for (auto& list : side.lists) {
                removed += expireBlocks(list, bounds[i]);
            }
        }
        Metric::record(Metric::SharedEvicted, 0, removed);
    }

    std::array<Side, 2> sides;
    std::array<std::atomic<int64_t>, 2> watermarks;
    std::atomic<uint64_t> next_sequence{0};
    std::mutex watermark_mutex;
    const int64_t window;
    const double threshold, alpha;
    const bool ivf;
    const size_t nlist, nprobes;
};

SharedJoinWindow::SharedJoinWindow(const JoinStrategyConfig& config, int64_t window_ms)
    : impl_(std::make_unique<Impl>(config, window_ms)) {}

SharedJoinWindow::~SharedJoinWindow() = default;

std::vector<SharedJoinWindow::Record> SharedJoinWindow::insertAndProbe(Record record, size_t side) {
    return impl_->insertAndProbe(std::move(record), side);
}

void SharedJoinWindow::advanceWatermarks(int64_t left, int64_t right) {
    impl_->advanceWatermarks(left, right);
}

}  // namespace sageFlow
