"""Compare native Shared and Cluster Join against the VSJoin layer ablations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess

import numpy as np


def make_oracle(path, window, threshold):
    count, dim = struct.unpack("<II", path.read_bytes()[:8])
    vectors = np.fromfile(path, offset=8, dtype="<f4").reshape(count, dim).astype("float64")
    norm = np.einsum("ij,ij->i", vectors, vectors)
    ts = np.arange(count) * 10
    result = set()
    for start in range(0, count, 128):
        end = start + 128
        distances = np.maximum(0, norm[start:end, None] + norm - 2 * vectors[start:end] @ vectors.T)
        mask = (distances <= (-np.log(threshold) / .1) ** 2) & (
            np.abs(ts[start:end, None] - ts) <= window
        )
        left, right = np.nonzero(mask)
        result.update(zip((left + start + 1).tolist(), (right + 1_000_000_000).tolist()))
    return result


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["method"], row["p"]), []).append(row)
    summary = []
    for (dataset, method, p), results in sorted(groups.items()):
        item = dict(dataset=dataset, method=method, p=p, repetitions=len(results))
        for field in ("execution_ms", "recall", "precision", "duplicates", "throughput", "p99_ms"):
            item[field] = statistics.median(row[field] for row in results)
        item["wall_range_ms"] = [min(row["execution_ms"] for row in results),
                                max(row["execution_ms"] for row in results)]
        item["breakdown"] = {
            name: {key: statistics.median(row["breakdown"][name][key] for row in results)
                   for key in ("calls", "total_ns")}
            for name in results[0]["breakdown"]
        }
        summary.append(item)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--datasets", nargs="+", default=["real96", "real600", "real3000"])
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--fair-shared", action="store_true")
    parser.add_argument("--metric-level", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--window-ms", type=int)
    parser.add_argument("--threshold", type=float, default=.95)
    parser.add_argument("--warm-rows", type=int)
    parser.add_argument("--sealed", action="store_true")
    parser.add_argument("--core-budget", action="store_true", help="Use exactly P CPUs for a P-worker case")
    parser.add_argument("--fast-emit", action="store_true", help="Enable zero-copy JoinFunction and lock-free per-worker collector")
    parser.add_argument("--watermark-period", type=int, default=64, help="Rows between watermark drains (0 disables periodic drains)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SAGEFLOW_LOG_LEVEL="error", SAGEFLOW_EVICTION_MULTIPLIER="1.5")
    threshold = args.threshold
    if not 0 < threshold <= 1:
        parser.error("threshold must be in (0, 1]")
    manifests = {}
    cases = []
    modes = ["shared_bf", "shared_ivf", "cluster_bf", "local_only", "prebuilt", "online"]
    if args.fair_shared:
        modes.insert(modes.index("shared_ivf") + 1, "shared_ivf_4")
    if args.sealed:
        modes += ["sealed_flat", "sealed_quantized", "sealed_shared_tail", "shared_ivf_12", "rebuild_flat"]
    if args.methods:
        if not set(args.methods) <= set(modes):
            parser.error("unknown method selection")
        modes = args.methods
    for dataset in args.datasets:
        path = args.fixtures / (dataset + ".bin")
        count, dim = struct.unpack("<II", path.read_bytes()[:8])
        window = args.window_ms or (1600 if count >= 600 else 5120)
        manifests[dataset] = dict(path=str(path), count=count, dim=dim, window=window,
                                  warm_rows=args.warm_rows if args.warm_rows is not None else min(128, count // 2),
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  oracle=make_oracle(path, window, threshold))
        cases.extend((dataset, mode, p, repeat) for mode in modes for p in args.workers
                     for repeat in range(args.repetitions))
    random.Random(42).shuffle(cases)
    manifest = {key: {k: v for k, v in data.items() if k != "oracle"} for key, data in manifests.items()}
    (args.output / "manifest.json").write_text(json.dumps({
        "datasets": manifest, "threshold": threshold, "affinity": sorted(os.sched_getaffinity(0)),
        "exe_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        "library_sha256": hashlib.sha256(Path("build/lib/libsageflow.so").read_bytes()).hexdigest(),
        "shared_completed_watermarks": args.fair_shared,
        "metric_level": args.metric_level,
        "shared_ivf_parameters": {"nlist": 16, "full_nprobes": 16, "limited_nprobes": [4, 12] if args.sealed else [4]}
        if args.fair_shared else None,
        "per_case_cpu_budget": args.core_budget,
        "watermark_period_rows": args.watermark_period, "fast_emit": args.fast_emit, "online_rebuild_updates": 128,
        "online_rebuild_interval_ms": 1000, "scope": "Native JoinOperator, FIFO replay, synchronous pair collector",
    }, indent=2) + "\n")
    rows = []
    with (args.output / "runs.jsonl").open("w") as ledger:
        for dataset, mode, p, repeat in cases:
            fixture = manifests[dataset]
            oracle = fixture["oracle"]
            name = f"{dataset}-{mode}-p{p}-r{repeat}"
            output = args.output / f"{name}.json"
            is_sealed = mode.startswith("sealed_")
            is_vsjoin = mode in ("local_only", "prebuilt", "online", "rebuild_flat") or is_sealed
            online_global = mode in ("online", "rebuild_flat") or is_sealed
            actual_method = "vsjoin" if is_vsjoin else "shared_ivf" if mode.startswith("shared_ivf_") else mode
            e = dict(env, BRISKFLOW_REPLAY_WARM_ROWS=str(fixture["warm_rows"]),
                     BRISKFLOW_REPLAY_WATERMARK_PERIOD=str(args.watermark_period),
                     BRISKFLOW_REPLAY_ZERO_COPY_JOIN=str(int(args.fast_emit)),
                     BRISKFLOW_REPLAY_LOCAL_COLLECTOR=str(int(args.fast_emit)),
                     BRISKFLOW_REPLAY_PREBUILD=str(int((mode == "prebuilt" or online_global))),
                     BRISKFLOW_REPLAY_REBUILD_MS="1000" if online_global else "0",
                     BRISKFLOW_REPLAY_REBUILD_COUNT="128",
                     BRISKFLOW_REPLAY_ORDERED_WARMUP=str(int(args.fair_shared)),
                     BRISKFLOW_REPLAY_SHARED_REFERENCE=str(int(args.fair_shared)),
                     BRISKFLOW_REPLAY_GLOBAL_LAYOUT="sealed" if mode == "sealed_flat"
                     else "quantized" if is_sealed else "rebuild",
                     BRISKFLOW_REPLAY_LOCAL_SHARDS="1" if mode == "sealed_shared_tail" else "0",
                     BRISKFLOW_REPLAY_IVF_NPROBES="16" if args.fair_shared and mode == "shared_ivf"
                     else "12" if mode == "shared_ivf_12" else "4")
            cmd = [args.exe, fixture["path"], output, actual_method, str(p),
                   str(threshold), str(fixture["window"]), "2", "0", str(args.metric_level), "0"]
            if is_sealed or mode == "rebuild_flat":
                cmd.append("bf")
            if args.core_budget:
                cpus = sorted(os.sched_getaffinity(0))
                if p > len(cpus):
                    raise ValueError("fewer available CPUs than requested workers")
                cmd = ["taskset", "-c", ",".join(map(str, cpus[:p]))] + cmd
            with output.with_suffix(".log").open("w") as log:
                subprocess.run(cmd, env=e, stdout=log, stderr=log, check=True, timeout=90)
            raw = json.loads(output.read_text())
            items = set(struct.iter_unpack("<QQ", Path(str(output) + ".pairs").read_bytes()))
            tp, fp, fn = len(items & oracle), len(items - oracle), len(oracle - items)
            wall = raw["execution_ns"] / 1e6
            row = dict(dataset=dataset, method=mode, p=p, repeat=repeat, execution_ms=wall,
                       throughput=raw["timed_inputs"] * 1000 / wall, p99_ms=raw["input_p99_ns"] / 1e6, tp=tp, fp=fp, fn=fn,
                       recall=tp / len(oracle), precision=tp / len(items) if items else 0,
                       duplicates=raw["raw_pairs"] - len(items), **raw)
            assert row["completed_tasks"] == row["enqueued_tasks"], name
            if args.metric_level:
                assert row["completed_tasks"] == row["breakdown"]["apply"]["calls"], name
            if is_vsjoin or (args.fair_shared and mode in ("shared_bf", "shared_ivf", "shared_ivf_4", "shared_ivf_12")):
                assert row["completed_tasks"] == row["input_records"], name
                assert fp == row["duplicates"] == 0, row
                assert mode in ("shared_ivf_4", "shared_ivf_12") or fn == 0, row
            if args.metric_level and args.fair_shared and mode.startswith("shared_ivf"):
                assert row["warm_ivf_train_calls"] == 2, name
                assert row["breakdown"]["ivf_rebuild"]["calls"] == 2, name
            if args.metric_level and args.fair_shared and mode == "shared_bf":
                assert row["breakdown"]["shared_comparisons"]["calls"] > 0, name
                assert row["breakdown"]["storage_insert"]["calls"] == 0, name
            if args.metric_level and is_vsjoin:
                assert row["completed_tasks"] == row["input_records"], name
                assert fp == fn == row["duplicates"] == 0, row
                assert row["breakdown"]["window_insert"]["calls"] == row["input_records"], name
                assert row["breakdown"]["storage_insert"]["calls"] == 0, name
                if mode == "prebuilt":
                    assert row["breakdown"]["global_rebuild_publish"]["calls"] == 1, name
                if online_global and fixture["count"] >= 600:
                    assert row["breakdown"]["global_rebuild_publish"]["calls"] > 1, name
                if is_sealed:
                    assert row["breakdown"]["vs_global_frozen_ranges"]["calls"] > 0, name
                if is_sealed and mode != "sealed_flat":
                    checked = row["breakdown"]["vs_global_bound_checks"]["calls"]
                    rejected = row["breakdown"]["vs_global_bound_rejects"]["calls"]
                    assert 0 <= rejected <= checked and checked > 0, name
            rows.append(row)
            print(json.dumps(row), file=ledger, flush=True)
    (args.output / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
