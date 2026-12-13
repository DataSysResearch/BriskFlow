# Two-stream window experiments

Standalone ARMv8.2+dotprod C++20 research replay. Use a machine with CPU IDs 0 through 15 available and Python with NumPy. Run here, choosing a new writable directory for each trial. The raw left/right streams are the paired vldb_real float32 binary files. No private input is included.

    export OUT=$(mktemp -d) OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE
    export DELTA_TMP=$OUT/input RES=$OUT/results PYTHONDONTWRITEBYTECODE=1
    python3 prepare.py /path/to/vldb_real
    bash build.sh
    python3 oracle.py
    python3 bench.py
    python3 full.py
    TAG='rank tail sched sync' python3 summary.py $RES/full.csv

The reference is the prior cross replay with shared helpers extracted. Fit on 512 prefix rows per side. Test starts at offset 768. The initial rank screen uses up to 6800 rows, overlapping the full trace. It is exploratory, not blind validation. The checked hashes refer to the complete suffixes. A rank of zero omits the projection. Tail 1 adds raw coordinate SQ8 after projected SQ8. Each row is published once in both roles. No GEMM in the replay. The online timer excludes setup, loading inputs, basis fit/check, sorting and serialization. Times include collecting every emitted ID pair. K_s is thousands of combined inputs/s. epoch99_ns is a processing interval relative to lane zero, not an arrival-to-result SLA. Real vectors use synthetic tick timestamps. All comparisons use an inclusive event-time bound.

For epoch e, new left scans all visible right, new right scans only pre-epoch left. Each thread publishes after writing its slice. Acquire of all progress counters at least e makes all inputs of e visible. Publication of e+2 requires completion of e on all lanes. Retention includes W+2J plus three batches, so publishing e+1 cannot overwrite a slot still read in e. No late input outside bounded jitter is supported. The input is a synchronized replay, not an asynchronous source implementation. Counter waits are blocking. Full sorted pair IDs, eligibility counts, threshold ties, wraps and forced delays are checked by oracle.py. Compile with FP contraction disabled for the final serial check. The projection bound assumes normalized finite rows, round-to-nearest, checked Gram error and at most 4096 coordinates. No fast-math.
