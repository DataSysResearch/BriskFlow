#pragma once

#include "common/data_types.h"
#include "operator/utils/join_strategy_config.h"

namespace sageFlow {

class VSJoinLayeredWindow {
public:
    using Record = std::shared_ptr<const VectorRecord>;
    using Matches = std::vector<Record>;

    VSJoinLayeredWindow(const JoinStrategyConfig& config, size_t owners, int64_t window_ms);
    ~VSJoinLayeredWindow();

    size_t localOwners() const;

    Matches insertAndProbe(Record record, size_t side, size_t owner);

    // The caller must have completed all inputs on each side older than its
    // watermark, including work waiting in upstream queues. Watermarks are inclusive.
    void advanceWatermarks(int64_t left, int64_t right);

    // Also supports prebuilding Global before a measured replay.
    bool rebuild();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sageFlow
