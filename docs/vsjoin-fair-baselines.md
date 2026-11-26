# Shared join baselines with completed watermarks

Enable use_completed_watermarks in a C++ JoinStrategyConfig or strategy TOML
for Shared BF or Shared IVF. Deliver completed watermarks through
JoinOperator::advanceJoinWatermarks. Call it only after inputs older than
each side's watermark have completed. Inputs older than the watermark are
rejected. The generic graph does not send watermarks automatically. Callers
who use its existing source interface keep the legacy Shared path unless
they enable this option.

The new Shared path and VSJoin Local use the same 32-record block layout,
immutable record references, inclusive timestamp filter, exponential L2
verification and output callback. Query snapshots hold block references
and their initialized prefixes, and release the directory lock before
scanning. A sequence number allocated while appending under the owner's
mutex determines the unique emitter. Both paths use completed watermarks
for physical eviction.

Shared BF has one directory per side, regardless of worker count. Shared
IVF has one mutable index per side. Its postings share the same directory
for all workers. IVF takes a snapshot of one centroid model and the
selected posting blocks, and retries selection if the model changes during
initial training. It starts with an untrained list and trains once per side
once at least twice nlist live records are available. It uses the configured
nlist and nprobes. The reference path uses fixed centroids after training.
VSJoin instead has one Local shard per worker and can publish a distinct
immutable Global index while ingestion continues.

## Replay

Build and prepare fixtures using the commands in vsjoin-layered-runtime.md.
Rebuild native_method_replay.cpp against the new library. Use the BGE real96,
real600, and real3000 fixtures for the main comparison.

~~~sh
out=/root/icpp-demo/deployment/reviews/2026-11-26-vsjoin-fair
fixtures=/root/icpp-demo/deployment/reviews/2026-11-24-vsjoin-implementation/fixtures
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 0-23 python test/method_matrix/run_vsjoin_layers.py "$out/replay-fair" "$fixtures" "$out/matrix" --fair-shared
taskset -c 0-23 python test/method_matrix/run_vsjoin_layers.py "$out/replay-fair" "$fixtures" "$out/timing-control" --fair-shared --datasets real3000 --methods shared_bf local_only --metric-level 0 --repetitions 5
taskset -c 0-23 python test/method_matrix/run_vsjoin_layers.py "$out/replay-fair" "$fixtures" "$out/fine-timing" --fair-shared --datasets real3000 --methods shared_bf local_only --workers 1 16 --metric-level 2
~~~

The fair matrix prewarms each strategy with the same prefix and drains
periodically for all methods. Shared BF, Shared IVF and VSJoin then advance
the same completed watermarks. Shared IVF trains both models before the
measured interval. The replay checks that all inputs completed and that the
exact methods reproduce the Float64 pair oracle with no duplicates.

The comparison of Shared BF and Local-only VSJoin isolates shared versus
partitioned state without Global work or differences in distance counts.
Shared IVF is reported with both 16 of 16 and 4 of 16 list probes. The
limited-probe baseline has its own measured recall. Cluster BF remains the
native centroid multicast reference, with its legacy state and output
behavior. The timing control disables only NativeJoinBreakdown. The legacy
compile-time counters remain enabled in both methods.
