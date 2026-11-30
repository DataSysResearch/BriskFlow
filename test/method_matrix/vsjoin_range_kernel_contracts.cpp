#include "operator/join_operator_methods/vsjoin_components/quantized_range.h"

#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace sageFlow;
using namespace sageFlow::join_detail;

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

Record record(uint64_t uid, std::vector<float>& values) {
    return std::make_shared<VectorRecord>(uid, 0, values.size(), DataType::Float32,
                                          reinterpret_cast<char*>(values.data()));
}

void checkQuantization() {
    std::mt19937 random(19);
    std::uniform_real_distribution<float> normal(-1.0F, 1.0F);
    std::uniform_real_distribution<float> outside(-8.0F, 8.0F);
    ComputeEngine engine;
    for (const size_t dim : {1, 15, 16, 17, 384, 4096}) {
        std::vector<Entry> entries;
        for (size_t i = 0; i < 40; ++i) {
            std::vector<float> values(dim);
            std::generate(values.begin(), values.end(), [&] { return normal(random); });
            entries.push_back({record(i, values), i});
        }
        QuantizedRange range;
        range.pack(entries);
        require(range.dimensions == dim, "failed to pack a valid range");
        for (size_t iteration = 0; iteration < 10; ++iteration) {
            std::vector<float> query(dim);
            std::generate(query.begin(), query.end(), [&] {
                return iteration % 2 ? normal(random) : outside(random);
            });
            auto input = record(50 + iteration, query);
            QuantizedQuery packed{input->data_, 1.0};
            require(packed.prepare(range), "failed to encode a finite query");
            for (size_t i = 0; i < entries.size(); ++i) {
                const auto level = quantizedSquaredLowerBound(packed.codes.data(), range.codes.data() + i * dim, dim);
                const double bound = std::ldexp(static_cast<double>(level), -2 * range.shift);
                const double distance = engine.EuclideanDistance(input->data_, entries[i].record->data_);
                require(bound <= distance * distance + 1e-10, "quantization exceeded true distance");
            }
        }
    }
}

void checkThresholdEdges() {
    ComputeEngine engine;
    std::mt19937 random(23);
    std::uniform_real_distribution<float> values(-1.0F, 1.0F);
    for (const size_t dim : {1, 16, 17, 384, 4096}) {
        std::vector<float> a(dim), b(dim);
        for (size_t i = 0; i < 40; ++i) {
            std::generate(a.begin(), a.end(), [&] { return values(random); });
            std::generate(b.begin(), b.end(), [&] { return values(random); });
            auto left = record(1, a);
            auto right = record(2, b);
            for (const double alpha : {0.1, 1.0, 350.0}) {
                const auto score = engine.Similarity(left->data_, right->data_, alpha);
                for (double threshold : {std::nextafter(score, 0.0), score, std::nextafter(score, 1.0), .95}) {
                    Probe query{*left, 3, -1, 1, threshold, alpha, 0, {}, {}};
                    require(query.withinThreshold(right->data_) == (score >= threshold),
                            "threshold verification differed from the reference");
                }
            }
        }
    }
}

void checkFallback() {
    std::vector<float> a{1.0F, std::numeric_limits<float>::infinity()};
    std::vector<float> b{0.0F, 2.0F};
    auto left = record(1, a);
    auto right = record(2, b);
    QuantizedRange range;
    range.pack({{left, 0}, {right, 1}});
    require(range.codes.empty(), "non-finite inputs should use the exact fallback");
    std::vector<float> tiny{std::numeric_limits<float>::denorm_min()};
    auto r = record(3, tiny);
    range.pack({{r, 1}});
    QuantizedQuery q{r->data_, 0.5};
    require(q.prepare(range), "subnormal input should not break encoding");
    require(quantizedSquaredLowerBound(q.codes.data(), range.codes.data(), 1) == 0,
            "the lower bound for identical rows must be zero");
}
}  // namespace

int main() {
    checkQuantization();
    checkThresholdEdges();
    checkFallback();
    std::cout << "VSJoin range kernels passed bound, threshold and fallback contracts\n";
}
