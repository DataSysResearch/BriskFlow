# Incremental Global ranges for VSJoin

VSJoin supports three Global layouts. The default rebuild layout retains
the existing IVF snapshot. The sealed and quantized layouts require
vsjoin_global_index_type = "bruteforce". They publish only newly sealed
sequence ranges. The quantized layout adds a conservative squared-L2
filter to the sealed flat rows. Candidate validation uses the same exact
score as Local and Shared joins.

~~~toml
algorithm = "vsjoin"
vsjoin_global_layout = "quantized"
vsjoin_global_index_type = "bruteforce"
vsjoin_rebuild_threshold = 128
vsjoin_rebuild_interval_ms = 1000
~~~

The publication scheduler builds all successful admissions between the
previous exclusive sequence cut and the next cut, subject to completed
event-time watermarks. Query readers pin a generation and read Local
entries at or beyond that generation's cut. Previous ranges remain alive
through references held by queries and newer generations. Later
publications drop ranges whose full timestamp span has expired. Payloads
remain immutable and are shared by the Local window and Global range.
Call advanceJoinWatermarks with the two completed frontiers to enable
reclamation. The generic StreamEnvironment source interface still needs
the application to provide those frontiers.

Every packed range uses a power-of-two coordinate scale shared by its
rows. For a difference of k quantization bins, the coordinate distance
is bounded below by max(k - 1, 0) times the bin width. Using the same
monotonic clipping for both operands preserves the bound. Integer
accumulation computes a lower bound on the squared L2 distance. Exact
verification handles threshold boundary matches and any data outside the
packed Float32 dimensions. The ARM64 path checks 16 coordinates at a
time with NEON. Other builds use the scalar implementation.

The public Local shard count defaults to one per query worker.
vsjoin_local_shards = 1 uses one shared Local tail per side. This option
exposes a control with the same Global layout and score to isolate the
contribution of owner sharding.

## Reproduce

Open the Coder workspace and follow the native build instructions in
vsjoin-layered-runtime.md. Compile native_method_replay.cpp and
vsjoin_range_kernel_contracts.cpp using the same flags. The scope is the
native C++ join path. Use the verified real3000 fixtures from the earlier
fair comparison.

~~~sh
out=/root/icpp-demo/deployment/reviews/2026-11-30-vsjoin-sealed-ranges
fixtures=/root/icpp-demo/deployment/reviews/2026-11-24-vsjoin-implementation/fixtures
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
methods="shared_bf shared_ivf shared_ivf_12 local_only online sealed_flat sealed_quantized sealed_shared_tail"
for window in 1600 12800; do
    taskset -c 0-15 python test/method_matrix/run_vsjoin_layers.py \
        "$out/native_method_replay" "$fixtures" "$out/reproduce-$window" \
        --fair-shared --sealed --core-budget --window-ms "$window" \
        --datasets real3000 --workers 1 4 8 16 --repetitions 3 --methods $methods
done
~~~

The core-budget option caps each process to P CPUs for P query workers.
Producer, collector and Global builder all share this budget. Each
configuration uses the same prewarm prefix and completed input
watermarks. The oracle checks pair sets and duplicate emissions, including
the finite-probe IVF accuracy trade-off. Global build record counts count
each row reconstructed at each publication. Packed checks and rejects
count threshold-eligible records screened by the lower bound, while
distance verification counts exclude packed scans and centroid distances.

Use the optional rebuild_flat mode to compare a whole-window BF Global
against sealed_flat. Both validate every candidate with the exact score.
The rebuild layout re-reads the previous covered range. The sealed
layout appends only the new range and retains older live ranges.
