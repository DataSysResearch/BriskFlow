#include "operator/join_operator_methods/shared_join_window.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace sageFlow;

namespace {
void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("shared window contract check failed");
    }
}

SharedJoinWindow::Record record(uint64_t uid, int64_t time, float value) {
    return std::make_shared<VectorRecord>(uid, time, 1, DataType::Float32,
                                          reinterpret_cast<char*>(&value));
}

void checkConcurrent(JoinAlgorithm algorithm) {
    JoinStrategyConfig config;
    config.algorithm = algorithm;
    config.ivf_nlist = 4;
    config.ivf_nprobes = 4;
    config.similarity_threshold = .99;
    constexpr size_t workers = 8;
    constexpr size_t rows = 96;
    constexpr int64_t width = 4;
    SharedJoinWindow window(config, width);
    using Pair = std::pair<uint64_t, uint64_t>;
    std::array<std::vector<Pair>, workers> actual;
    std::vector<Pair> expected;
    std::barrier start(static_cast<ptrdiff_t>(workers));
    std::vector<std::jthread> threads;
    auto id = [](size_t worker, size_t i) { return 1 + worker * rows + i; };
    for (size_t worker = 0; worker < workers; ++worker) {
        threads.emplace_back([&, worker] {
            const size_t side = worker % 2;
            start.arrive_and_wait();
            for (size_t i = 0; i < rows; ++i) {
                const auto timestamp = (i * 23) % rows;
                for (const auto& match : window.insertAndProbe(record(id(worker, i), timestamp, i % 3), side)) {
                    actual[worker].push_back(side == 0 ? Pair{id(worker, i), match->uid_}
                                                      : Pair{match->uid_, id(worker, i)});
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (size_t left = 0; left < workers; left += 2) {
        for (size_t right = 1; right < workers; right += 2) {
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < rows; ++j) {
                    const auto a = static_cast<int64_t>((i * 23) % rows);
                    const auto b = static_cast<int64_t>((j * 23) % rows);
                    if (i % 3 == j % 3 && std::abs(a - b) <= width) {
                        expected.emplace_back(id(left, i), id(right, j));
                    }
                }
            }
        }
    }
    std::vector<Pair> result;
    for (const auto& matches : actual) {
        result.insert(result.end(), matches.begin(), matches.end());
    }
    std::sort(result.begin(), result.end());
    std::sort(expected.begin(), expected.end());
    if (algorithm == JoinAlgorithm::HNSW) {
        require(std::adjacent_find(result.begin(), result.end()) == result.end());
        require(std::includes(expected.begin(), expected.end(), result.begin(), result.end()));
        require(result.size() * 100 >= expected.size() * 95);
    } else {
        require(result == expected);
    }

    window.advanceWatermarks(100, 100);
    require(window.insertAndProbe(record(10000, 100, 0), 0).empty());
    const auto matches = window.insertAndProbe(record(10001, 104, 0), 1);
    require(matches.size() == 1 && matches.front()->uid_ == 10000);
    try {
        window.insertAndProbe(record(10002, 99, 0), 0);
        require(false);
    } catch (const std::invalid_argument&) {
    }
    std::cout << (algorithm == JoinAlgorithm::HNSW ? "Shared HNSW" : algorithm == JoinAlgorithm::IVF ? "Shared IVF" : "Shared BF")
              << " verified " << expected.size() << " unordered pairs and expiry\n";
}
}  // namespace

int main() {
    checkConcurrent(JoinAlgorithm::BRUTEFORCE);
    checkConcurrent(JoinAlgorithm::IVF);
    checkConcurrent(JoinAlgorithm::HNSW);
}
