#pragma once

#include "common/data_types.h"
#include "operator/utils/join_strategy_config.h"

#include <memory>
#include <vector>

namespace sageFlow {

// Unified partitioned streaming similarity join window supporting:
//  1. ClusteredJoin (ClusterJoin, Sarma et al., VLDB 2014):
//     Static k-means++ centroid partitioning with exact Voronoi bisector + metric
//     ball boundary routing (multicast_k == 0) or top-k multicast (multicast_k > 0),
//     per-partition independent BF or IVF index, and exact zero-duplicate emission.
//  2. S3J (Adaptive Distributed Streaming Similarity Joins, Siachamis et al., DEBS 2023):
//     Two-layered adaptive metric-space partitioning with fine-grained logical clusters,
//     continuous per-cluster load monitoring, online hotspot cluster splitting via
//     2-means with exact metric-ball bounding radii, and load-balanced routing.
class PartitionedJoinWindow {
public:
    using Record = std::shared_ptr<const VectorRecord>;

    PartitionedJoinWindow(const JoinStrategyConfig& config, int64_t window_ms);
    ~PartitionedJoinWindow();

    std::vector<Record> insertAndProbe(Record record, size_t side);
    void advanceWatermarks(int64_t left, int64_t right);

    size_t currentClusterCount(size_t side) const;
    uint64_t adaptiveSplits(size_t side) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sageFlow
