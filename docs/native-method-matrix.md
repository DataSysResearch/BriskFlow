# Native method audit and matrix (2026-11-10)

Evaluate three independent methods: shared state/index; centroid multicast Cluster
Join; VSJoin Local/Global. Index type is a separate axis. Do not use the previous
PersistentVectorJoinRuntime / generation_range_join_v2 aliases as these baselines.

This audit preserves the existing JoinOperator algorithms and adds stage metrics.
The reference implementation is test/method_matrix/native_method_replay.cpp, with
run_matrix.py and summarize_matrix.py. It invokes real JoinOperator, JoinMethod,
WindowState, ConcurrencyManager, Index, and preferred upstream partitioners. FIFO
queues and the synchronous collecting sink belong to the diagnostic harness; the
full StreamEnvironment graph is not benchmarked by this runner.

## Current defects

- Shared BF/IVF hold a global query read lock and global insert write lock; the query
  can block all insertions. Shared window snapshots copy every record under a lock.
- BF methods scan window state but still insert into an unused shared Knn/Storage
  index. Shared IVF explicitly configured nlist/nprobes are overwritten in open().
- Small-window BF loses pairs under queued parallel ingestion when the eviction
  retention buffer is fixed to 1.5. The default larger high-P buffer masks this case.
- Cluster's indexed path uses one shared index pair, not per-partition indexes.
  k-way routing inserts duplicate UIDs into this pair and can multiply query output.
- VSJoin threshold config is ignored (method uses .8), index types are hard-coded
  Local=BF/Global=IVF, local Knn has no membership, global hits resolve only within
  the current partition, rebuild filtering uses wall clock instead of event time.
- VSJoin's factory partitioner is LSH but preferred upstream routing is Centroid;
  apply constructs another fresh router and can update another subtask's state.
- Controller replacement loses in-flight inserts and leaves duplicate shadow writes.
- HNSW query_for_join is an empty stub. IVF's strict >1e-6 threshold margin differs
  from the shared >= similarity contract.

These issues are reproduced by the native index/contract probes and functional
matrix. They remain open; passing a process exit code is not passing the method's
correctness/topology/parameter contract. Raw timings on invalid rows are diagnostic.

## Metrics

include/utils/metrics/native_join_breakdown.h instruments actual native functions.
One case per process; reset only before open; collect only after all apply calls
return and the operator/background thread is destroyed. Metric validation covers
exact counts, concurrent TLS merging, disabled modes, pause exclusion and a known
read-lock-held/write-lock-wait scenario under ASan/UBSan and TSan.

level=0 disables the added instrumentation, level=1 records coarse phases, level=2
adds the instrumented distance/similarity function timers using thread-local sums.
Legacy SAGEFLOW_ENABLE_METRICS remains ON in every case, so level0 is not a wholly
uninstrumented build. level0 and unavailable level1 distance rows must not be read
as measured zero. No process-global reset is performed while workers run.

Times are cumulative elapsed nanoseconds. candidate_fetch includes local/global
queries, record snapshots, UID resolution and candidate mathematics. These are
nested child rows, not independent wall-time slices. window_filter_and_copy excludes
candidate_fetch and JoinFunction; emit includes the synchronous sink child. Lock
acquisition includes uncontended overhead and scheduling, not pure futex sleep.
IVF query hold pauses for its condition wait, whose elapsed includes reacquisition.

distance_all means only the instrumented ComputeEngine EuclideanDistance and BF /
Cluster similarity functions, not every distance in the centroid router or a common
pure distance kernel. Routing training/setup is measured separately. queue_residence
starts after constructing the task but before enqueue-lock acquisition, so includes
that acquisition/push and overlaps enqueue. Unknown graph/queue idle/record preparation
subphases are not assigned fabricated measurements; inspect the parent/residual spans.

## Matrix and gates

- Shared: BF/IVF/HNSW; Cluster: BF/IVF/HNSW within centroid/multicast partitions.
- VSJoin: BF/IVF/HNSW Local/Global role combinations; unsupported or ignored options
  are explicit blocked cells, never rerun under another algorithm's name.
- P=1/2/4/8/16; synthetic control and cached real NVD/BGE subsets; cold/warm routing,
  multicast k=1/2/P, threshold, expiry, background rebuild, and metric controls.
- Baseline core/scale cases use 3 repetitions in seeded shuffled order. VSJoin,
  stress and controls are single diagnostics; no publication performance ranking.
- Record TP/FP/FN, precision, recall, raw/unique/duplicate outputs, routed and insert
  amplification, enqueued/completed task counts, worker distribution and all stages.
- Exact shared BF requires zero FP/FN. Approximate recall is reported, not forced
  to one. All strategies must obey the same final threshold filter; topology and
  explicit parameter contracts must also pass before performance comparisons.

Warm native routers are trained on this diagnostic dataset before timing; this is
not live cold-start or held-out ANN generalization evidence. Left/right native
routers are separate instances. Stream-qualified UIDs deliberately include mirrored
cross-stream matches and prevent accidental same-UID identity exclusion.

## Reproduction

See /root/icpp-demo/deployment/reviews/2026-11-10-native-methods/report.md for complete
source manifests, commands and measured values. All development and experiments ran
in Coder user/wza-briskflow. No paper or live service was updated. Earlier prototype
results are explicitly excluded. Relevant scripts and probes are in test/method_matrix/.
