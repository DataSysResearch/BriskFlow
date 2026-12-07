#include "operator/join_operator_methods/vsjoin_components/layered_window.h"
#include "utils/metrics/native_join_breakdown.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

using namespace sageFlow;

namespace {
void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("VSJoin contract check failed");
    }
}

VSJoinLayeredWindow::Record makeRecord(uint64_t uid, int64_t time, float scalar) {
    return std::make_shared<VectorRecord>(uid, time, 1, DataType::Float32,
                                    reinterpret_cast<char*>(&scalar));
}

void checkBoundaries(VSJoinIndexType index, VSJoinGlobalLayout layout = VSJoinGlobalLayout::REBUILD,
                     VSJoinIndexType local = VSJoinIndexType::BRUTEFORCE) {
    JoinStrategyConfig config;
    config.ivf_nlist = 4;
    config.ivf_nprobes = 4;
    config.vsjoin_local_index_type = local;
    config.vsjoin_local_index_type = local;
    config.vsjoin_global_index_type = index;
    config.vsjoin_global_layout = layout;
    config.vsjoin_rebuild_interval_ms = 0;
    config.similarity_alpha = 0.1;
    config.similarity_threshold = std::exp(-0.1);
    VSJoinLayeredWindow window(config, 3, 10);
    require(window.insertAndProbe(makeRecord(1, 0, 0), 0, 0).empty());
    require(window.insertAndProbe(makeRecord(2, 0, -10), 0, 2).empty());
    require(window.rebuild());
    require(!window.rebuild());
    require(window.insertAndProbe(makeRecord(3, 8, 0), 0, 2).empty());

    const auto mixed = window.insertAndProbe(makeRecord(4, 10, 1), 1, 1);
    require(mixed.size() == 2 && mixed[0]->uid_ == 1 && mixed[1]->uid_ == 3);
    window.advanceWatermarks(0, 11);
    require(window.rebuild());
    const auto late = window.insertAndProbe(makeRecord(5, 11, 1), 1, 1);
    require(late.size() == 1 && late[0]->uid_ == 3);
    require(window.insertAndProbe(makeRecord(6, 19, 0), 1, 0).empty());
    try {
        window.insertAndProbe(makeRecord(7, 10, 1), 1, 2);
        require(false);
    } catch (const std::invalid_argument&) {
    }
}

void checkConcurrentPublication(VSJoinGlobalLayout layout, size_t shards,
                                VSJoinIndexType local = VSJoinIndexType::BRUTEFORCE) {
    JoinStrategyConfig config;
    config.ivf_nlist = 4;
    config.ivf_nprobes = 4;
    config.vsjoin_local_index_type = local;
    config.vsjoin_rebuild_interval_ms = 0;
    config.similarity_threshold = 0.99;
    config.vsjoin_global_layout = layout;
    if (layout != VSJoinGlobalLayout::REBUILD) {
        config.vsjoin_global_index_type = VSJoinIndexType::BRUTEFORCE;
    }
    constexpr size_t owners = 8;
    constexpr size_t records_per_owner = 80;
    constexpr int64_t width = 3;
    VSJoinLayeredWindow window(config, shards, width);
    std::vector<std::pair<uint64_t, uint64_t>> actual;
    std::vector<std::pair<uint64_t, uint64_t>> expected;
    std::mutex output;
    std::barrier start(static_cast<ptrdiff_t>(owners + 1));
    std::atomic<size_t> finished{0};
    size_t generations = 0;
    std::jthread builder([&] {
        start.arrive_and_wait();
        while (finished.load() < owners) {
            generations += window.rebuild();
            std::this_thread::yield();
        }
        generations += window.rebuild();
    });
    auto uid = [](size_t owner, size_t i) { return 1 + owner * records_per_owner + i; };
    std::vector<std::jthread> workers;
    for (size_t owner = 0; owner < owners; ++owner) {
        workers.emplace_back([&, owner] {
            const auto side = owner % 2;
            std::vector<std::pair<uint64_t, uint64_t>> local;
            start.arrive_and_wait();
            for (size_t i = 0; i < records_per_owner; ++i) {
                const auto id = uid(owner, i);
                const auto timestamp = (i * 23) % records_per_owner;
                for (const auto& match : window.insertAndProbe(makeRecord(id, timestamp, i % 3), side, owner % shards)) {
                    local.push_back(side == 0 ? std::pair(id, match->uid_) : std::pair(match->uid_, id));
                }
            }
            std::lock_guard lock(output);
            actual.insert(actual.end(), local.begin(), local.end());
            ++finished;
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    builder.join();
    for (size_t l = 0; l < owners; l += 2) {
        for (size_t r = 1; r < owners; r += 2) {
            for (size_t i = 0; i < records_per_owner; ++i) {
                for (size_t j = 0; j < records_per_owner; ++j) {
                    const auto ti = static_cast<int64_t>((i * 23) % records_per_owner);
                    const auto tj = static_cast<int64_t>((j * 23) % records_per_owner);
                    if (i % 3 == j % 3 && std::abs(ti - tj) <= width) {
                        expected.emplace_back(uid(l, i), uid(r, j));
                    }
                }
            }
        }
    }
    require(generations > 0);
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    if (local == VSJoinIndexType::HNSW) {
        require(std::adjacent_find(actual.begin(), actual.end()) == actual.end());
        require(std::includes(expected.begin(), expected.end(), actual.begin(), actual.end()));
        require(actual.size() * 100 >= expected.size() * 95);
    } else {
        require(actual == expected);
    }
    std::cout << "concurrent rebuilds=" << generations << " unique pairs=" << actual.size() << '\n';
}
}  // namespace

int main() {
    checkBoundaries(VSJoinIndexType::BRUTEFORCE);
    checkBoundaries(VSJoinIndexType::IVF);
    checkBoundaries(VSJoinIndexType::BRUTEFORCE, VSJoinGlobalLayout::SEALED);
    checkBoundaries(VSJoinIndexType::BRUTEFORCE, VSJoinGlobalLayout::QUANTIZED);
    checkConcurrentPublication(VSJoinGlobalLayout::REBUILD, 8);
    checkConcurrentPublication(VSJoinGlobalLayout::SEALED, 8);
    checkConcurrentPublication(VSJoinGlobalLayout::QUANTIZED, 8);
    checkConcurrentPublication(VSJoinGlobalLayout::QUANTIZED, 1);
    checkBoundaries(VSJoinIndexType::BRUTEFORCE, VSJoinGlobalLayout::QUANTIZED, VSJoinIndexType::IVF);
    checkBoundaries(VSJoinIndexType::BRUTEFORCE, VSJoinGlobalLayout::QUANTIZED, VSJoinIndexType::HNSW);
    checkConcurrentPublication(VSJoinGlobalLayout::QUANTIZED, 1, VSJoinIndexType::IVF);
    checkConcurrentPublication(VSJoinGlobalLayout::QUANTIZED, 1, VSJoinIndexType::HNSW);
    std::cout << "VSJoin layered contracts passed\n";
}
