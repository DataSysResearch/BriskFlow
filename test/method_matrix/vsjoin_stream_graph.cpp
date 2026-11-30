#include "function/join_function.h"
#include "function/sink_function.h"
#include "operator/join_metrics.h"
#include "stream/data_stream_source/data_stream_source.h"
#include "stream/stream_environment.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

using namespace sageFlow;

namespace {
constexpr int64_t kRows = 160;
constexpr int64_t kWidth = 2;
constexpr int kDimensions = 16;

std::unique_ptr<VectorRecord> record(uint64_t uid, int64_t time, float value) {
    std::array<float, kDimensions> features{value};
    return std::make_unique<VectorRecord>(uid, time, kDimensions, DataType::Float32,
                                          reinterpret_cast<char*>(features.data()));
}

class Source : public DataStreamSource {
public:
    Source(std::string name, uint64_t base)
        : DataStreamSource(std::move(name), DataStreamSourceType::None), base_(base) {}

    std::unique_ptr<VectorRecord> Next() override {
        if (row_ == kRows) {
            return nullptr;
        }
        const int64_t t = (row_++ * 31) % kRows;
        return record(base_ + t, t, t % 3);
    }

private:
    uint64_t base_;
    int64_t row_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
    const std::string method = argc > 1 ? argv[1] : "vsjoin";
    if (method != "vsjoin" && method != "shared_bf" && method != "shared_ivf" && method != "vsjoin_quantized") {
        throw std::invalid_argument("expected vsjoin, vsjoin_quantized, shared_bf or shared_ivf");
    }
    auto& metrics = JoinMetrics::instance();
    metrics.reset();
    std::mutex mutex;
    std::condition_variable arrived;
    std::multiset<uint64_t> actual;
    std::multiset<uint64_t> expected;
    for (int64_t a = 0; a < kRows; ++a) {
        for (int64_t b = 0; b < kRows; ++b) {
            if (std::abs(a - b) <= kWidth && a % 3 == b % 3) {
                expected.insert((a + 1000) * 10000 + b + 2000);
            }
        }
    }
    StreamEnvironment env;
    auto left = std::make_shared<Source>("left", 1000);
    std::shared_ptr<Stream> right = std::make_shared<Source>("right", 2000);
    auto join = std::make_unique<JoinFunction>("vsjoin-graph",
        [](auto& l, auto& r) { return record(l->uid_ * 10000 + r->uid_, 0, 0); }, kDimensions);
    join->setWindow(kWidth, 1);
    auto sink = std::make_unique<SinkFunction>("verified-pairs", [&](auto& output) {
        {
            std::lock_guard lock(mutex);
            actual.insert(output->uid_);
        }
        arrived.notify_one();
    });
    auto joined = left->join(right, std::move(join), "vsjoin", .99, 8);
    if (method != "vsjoin") {
        JoinStrategyConfig config;
        config.algorithm = method == "vsjoin_quantized" ? JoinAlgorithm::VSJOIN
            : method == "shared_bf" ? JoinAlgorithm::BRUTEFORCE : JoinAlgorithm::IVF;
        config.similarity_threshold = .99;
        config.similarity_alpha = .1;
        config.dimension = kDimensions;
        config.window_size_ms = kWidth;
        config.step_size_ms = 1;
        config.ivf_nlist = 4;
        config.ivf_nprobes = 4;
        config.use_completed_watermarks = true;
        if (method == "vsjoin_quantized") {
            config.vsjoin_global_layout = VSJoinGlobalLayout::QUANTIZED;
            config.vsjoin_global_index_type = VSJoinIndexType::BRUTEFORCE;
            config.vsjoin_rebuild_threshold = 100;
        }
        config.inferDefaults();
        joined->setJoinStrategyConfig(config);
    }
    joined->writeSink(std::move(sink), 1);
    env.addStream(left);
    env.addStream(right);
    env.execute();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline &&
           (metrics.window_records_left_completed.load() != kRows ||
            metrics.window_records_right_completed.load() != kRows)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    {
        std::unique_lock lock(mutex);
        arrived.wait_until(lock, deadline, [&] { return actual.size() >= expected.size(); });
    }
    env.stop();
    env.awaitTermination();
    if (metrics.window_records_left_completed.load() != kRows ||
        metrics.window_records_right_completed.load() != kRows ||
        metrics.total_emits.load() != expected.size() || actual != expected) {
        throw std::runtime_error("StreamEnvironment join output differs from the pair oracle: " +
                                 std::to_string(actual.size()) + " vs " + std::to_string(expected.size()));
    }
    std::cout << "StreamEnvironment " << method << " graph matched " << expected.size() << " pairs\n";
}
