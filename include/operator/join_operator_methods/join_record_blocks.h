#pragma once

#include "common/data_types.h"
#include "compute_engine/compute_engine.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>

namespace sageFlow::join_detail {

using Record = std::shared_ptr<const VectorRecord>;
using Matches = std::vector<Record>;

constexpr auto kMinTime = std::numeric_limits<int64_t>::min();
constexpr auto kMaxTime = std::numeric_limits<int64_t>::max();

inline int64_t lowerBound(int64_t timestamp, int64_t width) {
    return timestamp < kMinTime + width ? kMinTime : timestamp - width;
}

inline int64_t upperBound(int64_t timestamp, int64_t width) {
    return timestamp > kMaxTime - width ? kMaxTime : timestamp + width;
}

struct Entry {
    Record record;
    uint64_t sequence = 0;
};

constexpr size_t kJoinBlockSize = 32;
struct Block {
    std::array<Entry, kJoinBlockSize> entries;
    size_t size = 0;
    int64_t min_time = kMaxTime;
    int64_t max_time = kMinTime;
};

struct BlockView {
    std::shared_ptr<const Block> block;
    size_t size;
};

using BlockList = std::deque<std::shared_ptr<Block>>;

// Call under the owning shard or shared index lock. Only initialized prefixes
// are read outside that lock. Appends only write previously unoccupied slots.
inline Block& writableBlock(BlockList& blocks) {
    if (blocks.empty() || blocks.back()->size == kJoinBlockSize) {
        blocks.push_back(std::make_shared<Block>());
    }
    return *blocks.back();
}

inline void appendEntry(Block& block, const Entry& entry) {
    block.entries[block.size++] = entry;
    block.min_time = std::min(block.min_time, entry.record->timestamp_);
    block.max_time = std::max(block.max_time, entry.record->timestamp_);
}

inline void captureBlocks(const BlockList& blocks, uint64_t cut, int64_t lo, int64_t hi,
                          std::vector<BlockView>& view) {
    for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
        const auto& block = *it;
        if (block->entries[block->size - 1].sequence < cut) {
            break;
        }
        if (block->min_time <= hi && block->max_time >= lo) {
            view.push_back({block, block->size});
        }
    }
}

inline size_t expireBlocks(BlockList& blocks, int64_t lo) {
    size_t removed = 0;
    std::erase_if(blocks, [&](const auto& block) {
        if (block->max_time >= lo) {
            return false;
        }
        removed += block->size;
        return true;
    });
    return removed;
}

inline double squaredRejectionLimit(double threshold, double alpha, int dimensions) {
    if (!(threshold >= std::numeric_limits<double>::min() && threshold <= 1 && alpha > 0 && std::isfinite(alpha))) {
        return std::numeric_limits<double>::infinity();
    }
    const double radius = -std::log(threshold) / alpha;
    const double squared = radius * radius;
    const double rounding = 16.0 * std::max(4, dimensions) * std::numeric_limits<double>::epsilon();
    return squared + rounding * std::max(1.0, squared);
}

struct Probe {
    const VectorRecord& record;
    uint64_t sequence;
    int64_t lo, hi;
    double threshold, alpha;
    uint64_t comparisons = 0;
    Matches matches;

    void verify(const Entry& entry) {
        const auto time = entry.record->timestamp_;
        if (entry.sequence >= sequence || time < lo || time > hi) {
            return;
        }
        ++comparisons;
        if (withinThreshold(entry.record->data_)) {
            matches.push_back(entry.record);
        }
    }

    void scan(const std::vector<BlockView>& view, uint64_t cut = 0) {
        for (const auto& prefix : view) {
            for (size_t i = 0; i < prefix.size; ++i) {
                const auto& entry = prefix.block->entries[i];
                if (entry.sequence >= cut) {
                    verify(entry);
                }
            }
        }
    }

    bool withinThreshold(const VectorData& candidate) {
        const auto& query = record.data_;
        if (query.type_ != DataType::Float32 || candidate.type_ != DataType::Float32 ||
            query.dim_ != candidate.dim_ || query.dim_ <= 0 || !std::isfinite(reject_above)) {
            return engine.Similarity(query, candidate, alpha) >= threshold;
        }

        NativeJoinBreakdown::Timer distance(NativeJoinBreakdown::Distance);
        const auto* a = reinterpret_cast<const float*>(query.data_.get());
        const auto* b = reinterpret_cast<const float*>(candidate.data_.get());
        constexpr int batch = 16;
        int offset = 0;
        double squared = 0;
        while (offset < query.dim_) {
            const int end = offset + std::min(batch, query.dim_ - offset);
            for (; offset < end; ++offset) {
                const double difference = static_cast<double>(a[offset]) - static_cast<double>(b[offset]);
                squared += difference * difference;
            }
            if (squared > reject_above) {
                return false;
            }
        }
        return std::exp(-alpha * std::sqrt(squared)) >= threshold;
    }

    ComputeEngine engine;
    const double reject_above = squaredRejectionLimit(threshold, alpha, record.data_.dim_);
};
}  // namespace sageFlow::join_detail
