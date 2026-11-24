#include "function/join_function.h"
#include "function/sink_function.h"
#include "stream/data_stream_source/data_stream_source.h"
#include "stream/stream_environment.h"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>

using namespace sageFlow;

namespace {
constexpr int64_t kRows = 160;
constexpr int64_t kWidth = 2;

std::unique_ptr<VectorRecord> record(uint64_t uid, int64_t time, float value) {
    auto raw = std::make_unique<char[]>(sizeof(value));
    std::memcpy(raw.get(), &value, sizeof(value));
    return std::make_unique<VectorRecord>(uid, time, 1, DataType::Float32, raw.release());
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

int main() {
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
        [](auto& l, auto& r) { return record(l->uid_ * 10000 + r->uid_, 0, 0); }, 1);
    join->setWindow(kWidth, 1);
    auto sink = std::make_unique<SinkFunction>("verified-pairs", [&](auto& output) {
        {
            std::lock_guard lock(mutex);
            actual.insert(output->uid_);
        }
        arrived.notify_one();
    });
    left->join(right, std::move(join), "vsjoin", .99, 8)->writeSink(std::move(sink), 1);
    env.addStream(left);
    env.addStream(right);
    env.execute();
    {
        std::unique_lock lock(mutex);
        arrived.wait_for(lock, std::chrono::seconds(8), [&] { return actual.size() >= expected.size(); });
    }
    env.stop();
    env.awaitTermination();
    if (actual != expected) {
        throw std::runtime_error("StreamEnvironment VSJoin output differs from the pair oracle: " +
                                 std::to_string(actual.size()) + " vs " + std::to_string(expected.size()));
    }
    std::cout << "StreamEnvironment VSJoin graph matched " << expected.size() << " pairs\n";
}
