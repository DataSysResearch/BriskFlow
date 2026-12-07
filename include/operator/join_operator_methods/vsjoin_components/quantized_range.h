#pragma once

#include "operator/join_operator_methods/join_record_blocks.h"

#include <cstring>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sageFlow::join_detail {

inline bool encodeRangeRow(const VectorData& data, int shift, int8_t* dest) {
    const auto* coordinates = reinterpret_cast<const float*>(data.data_.get());
    const double scale = std::ldexp(1.0, shift);
    for (int i = 0; i < data.dim_; ++i) {
        const auto value = static_cast<double>(coordinates[i]) * scale;
        if (!std::isfinite(value)) {
            return false;
        }
        dest[i] = static_cast<int8_t>(std::floor(std::clamp(value, -127.0, 127.0)));
    }
    return true;
}

inline uint32_t quantizedSquaredLowerBoundChunk(const int8_t* a, const int8_t* b, size_t len) {
    uint32_t sum = 0;
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint32x4_t low0 = vdupq_n_u32(0), low1 = low0, high0 = low0, high1 = low0;
    const auto one = vdupq_n_u16(1);
    for (; i + 16 <= len; i += 16) {
        const auto x = vld1q_s8(a + i);
        const auto y = vld1q_s8(b + i);
        const auto lo = vqsubq_u16(vreinterpretq_u16_s16(vabdl_s8(vget_low_s8(x), vget_low_s8(y))), one);
        const auto hi = vqsubq_u16(vreinterpretq_u16_s16(vabdl_high_s8(x, y)), one);
        low0 = vmlal_u16(low0, vget_low_u16(lo), vget_low_u16(lo));
        low1 = vmlal_high_u16(low1, lo, lo);
        high0 = vmlal_u16(high0, vget_low_u16(hi), vget_low_u16(hi));
        high1 = vmlal_high_u16(high1, hi, hi);
    }
    sum = vaddvq_u32(vaddq_u32(vaddq_u32(low0, low1), vaddq_u32(high0, high1)));
#endif
    for (; i < len; ++i) {
        const int lower = std::max(0, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])) - 1);
        sum += static_cast<uint32_t>(lower * lower);
    }
    return sum;
}

inline uint32_t quantizedSquaredLowerBound(const int8_t* a, const int8_t* b, size_t dimensions) {
    return quantizedSquaredLowerBoundChunk(a, b, dimensions);
}

// PDX-inspired blocked dimension-tiled quantized layout:
// Groups of kBlockRows (=16) vectors are laid out tile-by-tile where each tile
// covers kTileDims (=64) contiguous dimensions (= 1 Kunpeng-920 L1d cache line).
struct QuantizedRange {
    static constexpr size_t kBlockRows = 16;
    static constexpr size_t kTileDims = 64;

    std::vector<int8_t> codes;
    std::vector<int8_t> tiled_codes;
    size_t row_count = 0;
    int dimensions = 0;
    int shift = 0;

    bool empty() const { return tiled_codes.empty(); }

    size_t numTiles() const {
        return dimensions > 0 ? (static_cast<size_t>(dimensions) + kTileDims - 1) / kTileDims : 0;
    }

    void pack(const std::vector<Entry>& entries) {
        codes.clear();
        tiled_codes.clear();
        row_count = 0;
        dimensions = 0;
        shift = 0;
        if (entries.empty()) {
            return;
        }
        const int dim = entries.front().record->data_.dim_;
        if (dim <= 0 || dim > 4096) {
            return;
        }
        double magnitude = 0;
        for (const auto& entry : entries) {
            const auto& data = entry.record->data_;
            if (data.type_ != DataType::Float32 || data.dim_ != dim) {
                return;
            }
            const auto* x = reinterpret_cast<const float*>(data.data_.get());
            for (int i = 0; i < dim; ++i) {
                if (!std::isfinite(x[i])) {
                    return;
                }
                magnitude = std::max(magnitude, std::abs(static_cast<double>(x[i])));
            }
        }
        shift = magnitude > 0 ? 6 - std::ilogb(magnitude) : 0;
        dimensions = dim;
        row_count = entries.size();

        codes.resize(row_count * static_cast<size_t>(dimensions));
        for (size_t row = 0; row < row_count; ++row) {
            encodeRangeRow(entries[row].record->data_, shift, codes.data() + row * dimensions);
        }

        tiled_codes.resize(row_count * static_cast<size_t>(dimensions));
        const size_t ntiles = numTiles();
        size_t dst_offset = 0;
        for (size_t base = 0; base < row_count; base += kBlockRows) {
            const size_t rows_in_block = std::min(kBlockRows, row_count - base);
            for (size_t t = 0; t < ntiles; ++t) {
                const size_t d0 = t * kTileDims;
                const size_t dlen = std::min(kTileDims, static_cast<size_t>(dimensions) - d0);
                for (size_t r = 0; r < rows_in_block; ++r) {
                    const int8_t* src = codes.data() + (base + r) * static_cast<size_t>(dimensions) + d0;
                    std::memcpy(tiled_codes.data() + dst_offset, src, dlen);
                    dst_offset += dlen;
                }
            }
        }
    }
};

struct QuantizedQuery {
    const VectorData& data;
    double limit;
    std::vector<int8_t> codes;
    int encoded_shift = std::numeric_limits<int>::min();
    bool valid = false;
    double scaled_limit = 0;
    uint32_t scaled_limit_u32 = 0;

    bool prepare(const QuantizedRange& range) {
        if (data.type_ != DataType::Float32 || range.dimensions != data.dim_ ||
            range.empty() || !std::isfinite(limit)) {
            return false;
        }
        if (encoded_shift != range.shift) {
            codes.resize(data.dim_);
            encoded_shift = range.shift;
            scaled_limit = std::ldexp(limit, 2 * encoded_shift);
            valid = encodeRangeRow(data, encoded_shift, codes.data()) && std::isfinite(scaled_limit);
            if (valid) {
                if (scaled_limit < 0.0) {
                    scaled_limit_u32 = 0;
                } else if (scaled_limit >= static_cast<double>(std::numeric_limits<uint32_t>::max())) {
                    scaled_limit_u32 = std::numeric_limits<uint32_t>::max();
                } else {
                    scaled_limit_u32 = static_cast<uint32_t>(std::floor(scaled_limit));
                }
            }
        }
        return valid;
    }
};

}  // namespace sageFlow::join_detail
