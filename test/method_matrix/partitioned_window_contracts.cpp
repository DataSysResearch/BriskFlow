#include "operator/join_operator_methods/partitioned_join_window.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace sageFlow;

namespace {
#define require(cond) do { if (!(cond)) { std::cerr << "FAIL line " << __LINE__ << ": " #cond << std::endl; throw std::runtime_error("partitioned window contract failed"); } } while (0)

PartitionedJoinWindow::Record makeRec(uint64_t uid, int64_t ts, float x, float y) {
    float v[2] = {x, y};
    return std::make_shared<VectorRecord>(uid, ts, 2, DataType::Float32, reinterpret_cast<char*>(v));
}

void checkConcurrent(JoinAlgorithm alg, int multicast_k, bool skewed, const char* label) {
    JoinStrategyConfig config;
    config.algorithm = alg;
    config.dimension = 2;
    config.num_partitions = 4;
    config.clustered_multicast_k = multicast_k;
    config.clustered_training_samples = 32;
    config.s3j_num_centroids = 4;
    config.s3j_load_threshold = 0.2;
    config.s3j_enable_adaptive = true;
    config.similarity_alpha = 0.1;
    config.similarity_threshold = 0.95;  // radius ~= 0.513
    constexpr size_t workers = 8;
    constexpr size_t rows = 120;
    constexpr int64_t width = 6;
    PartitionedJoinWindow window(config, width);

    using Pair = std::pair<uint64_t, uint64_t>;
    std::array<std::vector<Pair>, workers> actual;
    std::vector<Pair> expected;
    std::barrier start(static_cast<ptrdiff_t>(workers));
    std::vector<std::jthread> threads;

    auto id = [](size_t w, size_t i) { return 1 + w * rows + i; };
    auto coords = [&](size_t i) -> std::pair<float, float> {
        if (skewed && i % 5 != 0) {
            // 80% hotspot concentrated around (0, 0) with small jitter -> triggers S3J hotspot split!
            return {0.1f * static_cast<float>(i % 4), 0.1f * static_cast<float>((i / 4) % 4)};
        }
        const float cluster = static_cast<float>((i % 4) * 10);
        return {cluster + 0.05f * static_cast<float>(i % 3), cluster};
    };

    for (size_t w = 0; w < workers; ++w) {
        threads.emplace_back([&, w] {
            const size_t side = w % 2;
            start.arrive_and_wait();
            for (size_t i = 0; i < rows; ++i) {
                const auto ts = static_cast<int64_t>((i * 23) % rows);
                auto [x, y] = coords(i);
                for (const auto& m : window.insertAndProbe(makeRec(id(w, i), ts, x, y), side)) {
                    actual[w].push_back(side == 0 ? Pair{id(w, i), m->uid_} : Pair{m->uid_, id(w, i)});
                }
            }
        });
    }
    for (auto& t : threads) t.join();

    for (size_t l = 0; l < workers; l += 2) {
        for (size_t r = 1; r < workers; r += 2) {
            for (size_t i = 0; i < rows; ++i) {
                auto [xi, yi] = coords(i);
                const auto ti = static_cast<int64_t>((i * 23) % rows);
                for (size_t j = 0; j < rows; ++j) {
                    const auto tj = static_cast<int64_t>((j * 23) % rows);
                    if (std::abs(ti - tj) > width) continue;
                    auto [xj, yj] = coords(j);
                    const double dx = static_cast<double>(xi) - static_cast<double>(xj);
                    const double dy = static_cast<double>(yi) - static_cast<double>(yj);
                    const double sim = std::exp(-0.1 * std::sqrt(dx * dx + dy * dy));
                    if (sim >= 0.95) {
                        expected.emplace_back(id(l, i), id(r, j));
                    }
                }
            }
        }
    }

    std::vector<Pair> res;
    for (const auto& v : actual) res.insert(res.end(), v.begin(), v.end());
    std::sort(res.begin(), res.end());
    std::sort(expected.begin(), expected.end());

    // Zero duplicates & 100% precision always required
    require(std::adjacent_find(res.begin(), res.end()) == res.end());
    require(std::includes(expected.begin(), expected.end(), res.begin(), res.end()));
    if (multicast_k == 0) {
        // Exact bisector / metric-ball modes MUST achieve 100.000% Exact Recall!
        require(res == expected);
    } else {
        require(res.size() * 100 >= expected.size() * 90);
    }
    require(window.currentClusterCount(0) >= 2 && window.currentClusterCount(1) >= 2);
    if (alg == JoinAlgorithm::S3J && skewed) {
        require(window.adaptiveSplits(0) + window.adaptiveSplits(1) > 0);
    }

    // Watermark expiry check
    window.advanceWatermarks(200, 200);
    require(window.insertAndProbe(makeRec(90000, 200, 0.0f, 0.0f), 0).empty());
    const auto post = window.insertAndProbe(makeRec(90001, 204, 0.0f, 0.0f), 1);
    require(post.size() == 1 && post.front()->uid_ == 90000);
    try {
        window.insertAndProbe(makeRec(90002, 199, 0.0f, 0.0f), 0);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    std::cout << label << " verified " << res.size() << "/" << expected.size()
              << " pairs, clusters=(" << window.currentClusterCount(0) << "," << window.currentClusterCount(1)
              << "), splits=(" << window.adaptiveSplits(0) << "," << window.adaptiveSplits(1) << ")\n";
}
}  // namespace

int main() {
    checkConcurrent(JoinAlgorithm::CLUSTERED_JOIN, 0, false, "ClusterJoin-Exact (k=0)");
    checkConcurrent(JoinAlgorithm::CLUSTERED_JOIN, 2, false, "ClusterJoin-Top2 (k=2)");
    checkConcurrent(JoinAlgorithm::S3J, 0, false, "S3J-Uniform (DEBS'23)");
    checkConcurrent(JoinAlgorithm::S3J, 0, true,  "S3J-Skewed-AdaptiveSplit (DEBS'23)");
    std::cout << "PartitionedJoinWindow contracts passed\n";
}
