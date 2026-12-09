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

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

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

inline double squaredAcceptLimit(double threshold, double alpha, int dimensions) {
    if (!(threshold >= std::numeric_limits<double>::min() && threshold <= 1 && alpha > 0 && std::isfinite(alpha))) {
        return -1.0;
    }
    const double radius = -std::log(threshold) / alpha;
    const double squared = radius * radius;
    const double rounding = 16.0 * std::max(4, dimensions) * std::numeric_limits<double>::epsilon();
    return std::max(0.0, squared - rounding * std::max(1.0, squared));
}


inline float squaredL2F32Fast(const float* a, const float* b, int dim) {
    int offset = 0;
    float sum = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; offset + 16 <= dim; offset += 16) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + offset), vld1q_f32(b + offset));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + offset + 4), vld1q_f32(b + offset + 4));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(a + offset + 8), vld1q_f32(b + offset + 8));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(a + offset + 12), vld1q_f32(b + offset + 12));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
    }
    for (; offset + 4 <= dim; offset += 4) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + offset), vld1q_f32(b + offset));
        acc0 = vfmaq_f32(acc0, d0, d0);
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
    for (; offset < dim; ++offset) {
        const float diff = a[offset] - b[offset];
        sum += diff * diff;
    }
    return sum;
}

inline double squaredL2Float32(const float* a, const float* b, int dim) {
    int offset = 0;
    double squared = 0.0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    for (; offset + 8 <= dim; offset += 8) {
        const float32x4_t va0 = vld1q_f32(a + offset);
        const float32x4_t vb0 = vld1q_f32(b + offset);
        const float32x4_t va1 = vld1q_f32(a + offset + 4);
        const float32x4_t vb1 = vld1q_f32(b + offset + 4);
        const float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(va0)), vcvt_f64_f32(vget_low_f32(vb0)));
        const float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(va0), vcvt_high_f64_f32(vb0));
        const float64x2_t d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(va1)), vcvt_f64_f32(vget_low_f32(vb1)));
        const float64x2_t d3 = vsubq_f64(vcvt_high_f64_f32(va1), vcvt_high_f64_f32(vb1));
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
        acc2 = vfmaq_f64(acc2, d2, d2);
        acc3 = vfmaq_f64(acc3, d3, d3);
    }
    squared = vaddvq_f64(vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3)));
#endif
    for (; offset < dim; ++offset) {
        const double diff = static_cast<double>(a[offset]) - static_cast<double>(b[offset]);
        squared += diff * diff;
    }
    return squared;
}

inline double fastL2Distance(const VectorData& a, const VectorData& b, ComputeEngine& engine) {
    if (a.type_ == DataType::Float32 && b.type_ == DataType::Float32 && a.dim_ == b.dim_ && a.dim_ > 0) {
        return std::sqrt(squaredL2Float32(
            reinterpret_cast<const float*>(a.data_.get()),
            reinterpret_cast<const float*>(b.data_.get()),
            a.dim_));
    }
    return engine.EuclideanDistance(a, b);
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
        const int dim = query.dim_;
        int offset = 0;
        double squared = 0.0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        float64x2_t acc2 = vdupq_n_f64(0.0);
        float64x2_t acc3 = vdupq_n_f64(0.0);
        constexpr int kNeonBatch = 32;
        while (offset + 8 <= dim) {
            const int batch_end = std::min(dim & ~7, offset + kNeonBatch);
            for (; offset + 8 <= batch_end; offset += 8) {
                const float32x4_t va0 = vld1q_f32(a + offset);
                const float32x4_t vb0 = vld1q_f32(b + offset);
                const float32x4_t va1 = vld1q_f32(a + offset + 4);
                const float32x4_t vb1 = vld1q_f32(b + offset + 4);
                const float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(va0)), vcvt_f64_f32(vget_low_f32(vb0)));
                const float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(va0), vcvt_high_f64_f32(vb0));
                const float64x2_t d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(va1)), vcvt_f64_f32(vget_low_f32(vb1)));
                const float64x2_t d3 = vsubq_f64(vcvt_high_f64_f32(va1), vcvt_high_f64_f32(vb1));
                acc0 = vfmaq_f64(acc0, d0, d0);
                acc1 = vfmaq_f64(acc1, d1, d1);
                acc2 = vfmaq_f64(acc2, d2, d2);
                acc3 = vfmaq_f64(acc3, d3, d3);
            }
            const float64x2_t sum01 = vaddq_f64(acc0, acc1);
            const float64x2_t sum23 = vaddq_f64(acc2, acc3);
            squared = vaddvq_f64(vaddq_f64(sum01, sum23));
            if (squared > reject_above) {
                return false;
            }
        }
        for (; offset < dim; ++offset) {
            const double difference = static_cast<double>(a[offset]) - static_cast<double>(b[offset]);
            squared += difference * difference;
        }
        if (squared > reject_above) {
            return false;
        }
        if (squared < accept_below) {
            return true;
        }
        return engine.Similarity(query, candidate, alpha) >= threshold;
#else
        constexpr int batch = 16;
        while (offset < dim) {
            const int end = offset + std::min(batch, dim - offset);
            for (; offset < end; ++offset) {
                const double difference = static_cast<double>(a[offset]) - static_cast<double>(b[offset]);
                squared += difference * difference;
            }
            if (squared > reject_above) {
                return false;
            }
        }
        return std::exp(-alpha * std::sqrt(squared)) >= threshold;
#endif
    }

    ComputeEngine engine;
    const double reject_above = squaredRejectionLimit(threshold, alpha, record.data_.dim_);
    const double accept_below = squaredAcceptLimit(threshold, alpha, record.data_.dim_);
};
}  // namespace sageFlow::join_detail
