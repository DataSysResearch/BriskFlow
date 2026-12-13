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

## Archived study

Read [the study and caveats](STUDY.zh.md) first. Use a fresh OUT and RES for every full run. For an independent audit of the shipped tables, run python3 audit.py results. Only that command rewrites the derived medians.csv. To run additional suites after the commands above, use the following order.

    for exe in adaptive slab elastic; do python3 oracle.py "$exe"; done
    python3 online.py
    python3 stages.py
    python3 beyond.py
    python3 phase.py
    python3 promotion.py
    python3 sync.py
    python3 skew.py
    python3 skew.py guided
    python3 transitions.py
    python3 confirm.py
    python3 audit.py "$RES"
    KEY='case P' TAG=mode python3 summary.py "$RES/confirm.csv"

confirm.py uses 16 and 32 CPU IDs. By default it tests ref, fixed and auto. To include the fourth shared GEMM control, set DELTA_SRC to the previous vsjoin_delta directory containing run.py, DELTA_BIN to its built replay executable, and make libsageflow and OpenBLAS available through LD_LIBRARY_PATH. That historical native control depends on a separate unmerged workspace and is not included here. The standalone implementation needs no such library. The initial exploratory screen preceded disabling FP contraction. Its performance is not used as confirmatory evidence. The first phase/lazy sweep preceded adding the two promotion modes to elastic.cpp. Use promotion.csv for direct comparisons involving promotion.

- window.cpp is the initial matched ablation. adaptive.cpp adds sampling every 32 batches and delayed feedback. slab.cpp adds cohort-scoped selection and masks for temporally interior tiles. The guided binary switches from queue work to small cyclic tiles when imbalance is detected. elastic.cpp explores lazy and rate-dependent modes. Snapshots are kept distinct to avoid contaminating measured controls with later dispatch code.
- tail 0 omits secondary SQ, 1 is fixed cascade, 2 selects rank from samples, 3 and 4 initialize secondary SQ on first or eighth demand. Modes 5 through 7 track rate changes. Mode 5 omits old-row promotion. Modes 6 and 7 also consider present demand and promote cold rows selectively or in full. No decision based on samples can by itself suppress an output pair.
- flip 0 uses a constant stride, 1 turns dense halfway and 2 alternates every 2048 ticks in elastic. Phase and promotion use the same suffix prepared by beyond.py. Epoch latency is relative to the start on lane zero. The reported wait counter includes time in publication and explicit barriers. Results measure operator execution only.
- Results are checked by complete sorted pair IDs and the number of time-eligible combinations within each trace. Synthetic oracle runs additionally compare individual pair IDs against an independent computation. Transition stress checks the analytic one-hot criterion and exercises the old-row refresh opportunity. The contract lines correspond to window, adaptive, slab, elastic and the transition suite in that order. Real input files and executables are not committed.
