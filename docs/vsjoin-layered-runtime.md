# VSJoin layered runtime

The C++ execution graph and native replay reach the same VSJoin path through
JoinOperator::apply. The Stream string API accepts "vsjoin" and the existing
VSJoin strategy configuration also selects this path.

## Record ownership and matching

Each input is delivered to one worker. That worker appends the record to its
side of its own Local shard. Payloads use immutable shared ownership. Readers
hold a shard mutex only while taking references to the time blocks and their
visible prefixes. Distance calculations run after unlocking.

A shard assigns a sequence number inside the append critical section. A
query considers only opposite-side entries with smaller sequence numbers.
If a smaller sequence has been assigned but the append is still in flight,
the snapshot waits for that shard's mutex. This makes the second admission
responsible for the pair even if the two workers probe in a different order.
The input contract is one admission per record, with UIDs unique on each side.

Local scans all time-eligible shards for exact matches. Global uses one
immutable generation for both sides. A generation declares an exclusive
sequence cut and contains the eligible entries with sequences below it. The
query probes Global once and scans Local at or beyond that cut. A reader
keeps its generation alive until it finishes. Local retains references to
the active window to support older readers and later rebuilds.

Global BF scans the immutable entries. Global IVF uses centroid lists with
postings sorted by distance to the centroid. Time intervals and the triangle
inequality reduce candidates. The final predicate uses the configured decay,
similarity threshold and inclusive event-time window. Exact IVF examines
every list whose bounds allow a match. The shared IVF probe count does not
limit this search. Local IVF and HNSW configurations are rejected at open.
Legacy VSJoin partition settings still parse. The execution graph uses
single-recipient RoundRobin for this exact mode.

## Publication and event time

With a positive rebuild interval, the background worker attempts publication
when enough updates have accumulated or the timer expires. It snapshots Local
through a sequence cut, builds both sides off the query path and publishes
them together. The timer controls scheduling. A completed event-time
watermark controls expiry. A zero rebuild interval leaves scheduling to the
caller. The replay uses this for both Local-only and prebuilt ablations.

After draining all inputs older than the two proposed watermarks, call
advanceVSJoinWatermarks(left, right) on the open operator. Future records must
be at least their side's watermark. A block is reclaimed once its maximum
event time falls outside every possible future opposite-side match. Rebuild
also removes those records from Global. The generic StreamEnvironment source
interface currently carries records and EOF. A caller without an explicit
completed-watermark signal retains Local history, while every query still
applies the requested temporal predicate.

## Reproduce on the Coder workspace

Run from /root/icpp-demo/sageFlow using the deployment environment and the
existing vendor headers.

~~~sh
source /root/icpp-demo/deployment/env.sh
cmake -S . -B build -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_TESTING=OFF -DSAGEFLOW_ENABLE_METRICS=ON
cmake --build build --target sageflow -j 8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SAGEFLOW_LOG_LEVEL=error
out=/root/icpp-demo/deployment/reviews/2026-11-24-vsjoin-implementation
mkdir -p "$out/fixtures"
python test/method_matrix/prepare_data.py --dataset ../sage-examples/data/icpp_demo/nvd_2024_q1_3k --output "$out/fixtures" --include-real3000
flags="-std=c++20 -O2 -pthread -DSAGEFLOW_ENABLE_METRICS=1 -Iinclude -I../vendor/spdlog/include -I../vendor/fmt/include -I../vendor/tomlplusplus/include"
for name in native_method_replay vsjoin_layered_contracts vsjoin_stream_graph; do
    g++ $flags "test/method_matrix/$name.cpp" -Lbuild/lib -lsageflow -Wl,-rpath,"$PWD/build/lib" -o "$out/$name"
done
"$out/vsjoin_layered_contracts"
"$out/vsjoin_stream_graph"
taskset -c 0-23 python test/method_matrix/run_vsjoin_layers.py "$out/native_method_replay" "$out/fixtures" "$out/reproduction"
~~~

The matrix records 90 configurations with three repetitions, an exact pair
oracle, per-input completion p99, routed and completed tasks, and candidate
counts and stage times. The replay includes a synchronous result collector.
Base and published sequence ranges are disjoint for any one query. Native
timers include their nested stages, and worker elapsed totals can exceed
makespan. The vs_local_comparisons, vs_global_comparisons and
vs_evicted_records rows put counts in the calls field.
