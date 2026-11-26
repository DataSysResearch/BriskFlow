#pragma once

#include "common/data_types.h"
#include "operator/utils/join_strategy_config.h"

namespace sageFlow {

// Each stream has one shared directory. IVF divides that directory into
// posting lists by centroid, with the same index visible to all workers.
class SharedJoinWindow {
public:
    using Record = std::shared_ptr<const VectorRecord>;

    SharedJoinWindow(const JoinStrategyConfig& config, int64_t window_ms);
    ~SharedJoinWindow();

    std::vector<Record> insertAndProbe(Record record, size_t side);
    void advanceWatermarks(int64_t left, int64_t right);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sageFlow
