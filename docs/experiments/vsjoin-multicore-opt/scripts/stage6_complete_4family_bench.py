import json
import os
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

BIN = "/tmp/stage4b_bin/native_method_replay"
OUT_DIR = Path("/root/icpp-demo/deployment/reviews/2026-12-08-stage6-4family")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S4_DIR = Path("/root/icpp-demo/deployment/reviews/2026-12-08-stage4-orthogonal")
SIFT12K = str(S4_DIR / "sift12k.bin")
SIFT25K = str(S4_DIR / "sift25k.bin")
REAL3K  = "/root/icpp-demo/deployment/reviews/2026-11-30-vsjoin-sealed-ranges/fixtures/real3000.bin"
REAL9K  = "/root/icpp-demo/deployment/reviews/2026-12-07-stage3-ebr-numa/fixtures/real9000.bin"
SKEW12K = str(OUT_DIR / "skew_drift12k.bin")

def load_bin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(n, d)

# Build a realistic Skewed + Concept-Drift 12K x 128D stream from real SIFT vectors:
# Rows 0..5999: 70% drawn from SIFT cluster A (tight neighborhood around vec 0) + 30% background SIFT
# Rows 6000..11999: concept drift -> hotspot shifts to SIFT cluster B (tight neighborhood around vec 5000)
def prepare_skew_drift():
    if Path(SKEW12K).exists():
        return
    base = load_bin(SIFT25K)
    rng = np.random.default_rng(2026)
    cA = base[0]
    cB = base[5000]
    simsA = base @ cA
    simsB = base @ cB
    poolA = base[np.argsort(-simsA)[:1500]]
    poolB = base[np.argsort(-simsB)[:1500]]
    out = np.empty((12000, base.shape[1]), dtype=np.float32)
    for i in range(12000):
        if i < 6000:
            if rng.random() < 0.70:
                v = poolA[rng.integers(0, len(poolA))] + rng.normal(0, 0.015, size=base.shape[1]).astype(np.float32)
            else:
                v = base[rng.integers(0, len(base))]
        else:
            if rng.random() < 0.70:
                v = poolB[rng.integers(0, len(poolB))] + rng.normal(0, 0.015, size=base.shape[1]).astype(np.float32)
            else:
                v = base[rng.integers(0, len(base))]
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        out[i] = v
    with open(SKEW12K, "wb") as f:
        f.write(struct.pack("<II", 12000, base.shape[1]))
        f.write(np.ascontiguousarray(out, dtype=np.float32).tobytes())
    print(f"Prepared Skew + Concept-Drift dataset: {SKEW12K}", flush=True)

prepare_skew_drift()

_ORACLE = {}
def get_oracle(dataset_path, window_ms, threshold, alpha=0.1):
    key = (dataset_path, window_ms, threshold)
    if key in _ORACLE:
        return _ORACLE[key]
    t0 = time.time()
    vecs = load_bin(dataset_path).astype(np.float64)
    n, w_rows = vecs.shape[0], window_ms // 10
    r2_bound = (-np.log(threshold) / alpha + 1e-9) ** 2
    norms2 = np.sum(vecs * vecs, axis=1)
    pairs = set()
    for i0 in range(0, n, 512):
        i1 = min(n, i0 + 512)
        j0, j1 = max(0, i0 - w_rows), min(n, i1 + w_rows)
        d2 = np.maximum(0.0, norms2[i0:i1, None] + norms2[None, j0:j1] - 2.0 * (vecs[i0:i1] @ vecs[j0:j1].T))
        ii, jj = np.arange(i0, i1)[:, None], np.arange(j0, j1)[None, :]
        ri, ci = np.nonzero((np.abs(ii - jj) <= w_rows) & (d2 <= r2_bound))
        if ri.size > 0:
            keep = np.exp(-alpha * np.sqrt(d2[ri, ci])) >= threshold
            for r, c in zip(ri[keep], ci[keep]):
                pairs.add((int(i0 + r + 1), int(1000000000 + j0 + c)))
    print(f"[Oracle] {Path(dataset_path).name} w={window_ms} th={threshold}: {len(pairs)} exact pairs ({time.time()-t0:.2f}s)", flush=True)
    _ORACLE[key] = pairs
    return pairs

def run_case(tag, dataset, method, p, threshold, window_ms, k=0, global_type="bf", local_type="bf",
             layout="quantized", rebuild_count=128, compact_threshold=1024, local_shards=1,
             ivf_nlist=32, ivf_nprobes=8, hnsw_m=16, hnsw_efc=32, hnsw_efs=32,
             s3j_centroids=24, s3j_load_th=0.25, cluster_parts=0, wm_period=512):
    out_json = str(OUT_DIR / f"{tag}.json")
    env = os.environ.copy()
    env.update({
        "BRISKFLOW_REPLAY_ZERO_COPY_JOIN": "1",
        "BRISKFLOW_REPLAY_LOCAL_COLLECTOR": "1",
        "BRISKFLOW_REPLAY_SHARED_REFERENCE": "1",
        "BRISKFLOW_REPLAY_WATERMARK_PERIOD": str(wm_period),
        "BRISKFLOW_REPLAY_REBUILD_MS": "5",
        "BRISKFLOW_REPLAY_REBUILD_COUNT": str(rebuild_count),
        "BRISKFLOW_REPLAY_COMPACT_THRESHOLD": str(compact_threshold),
        "BRISKFLOW_REPLAY_LOCAL_SHARDS": str(local_shards),
        "BRISKFLOW_REPLAY_GLOBAL_LAYOUT": layout,
        "BRISKFLOW_REPLAY_IVF_NLIST": str(ivf_nlist),
        "BRISKFLOW_REPLAY_IVF_NPROBES": str(ivf_nprobes),
        "BRISKFLOW_REPLAY_HNSW_M": str(hnsw_m),
        "BRISKFLOW_REPLAY_HNSW_EF_CONSTRUCTION": str(hnsw_efc),
        "BRISKFLOW_REPLAY_HNSW_EF_SEARCH": str(hnsw_efs),
        "BRISKFLOW_REPLAY_S3J_CENTROIDS": str(s3j_centroids),
        "BRISKFLOW_REPLAY_S3J_LOAD_THRESHOLD": str(s3j_load_th),
    })
    if cluster_parts > 0:
        env["BRISKFLOW_REPLAY_CLUSTER_PARTITIONS"] = str(cluster_parts)
    cmd = [BIN, dataset, out_json, method, str(p), str(threshold), str(window_ms),
           str(k), "1", "2", "0", global_type, local_type]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Case {tag} failed: {res.stderr}\n{res.stdout}")
    d = json.loads(Path(out_json).read_text())
    raw = Path(out_json + ".pairs").read_bytes()
    Path(out_json + ".pairs").unlink(missing_ok=True)
    arr = np.frombuffer(raw, dtype=np.uint64).reshape(-1, 2) if raw else np.empty((0, 2), dtype=np.uint64)
    actual = set(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))
    ora = get_oracle(dataset, window_ms, threshold)
    tp = len(actual & ora)
    R = tp / len(ora) * 100.0 if ora else 100.0
    P = tp / len(actual) * 100.0 if actual else 100.0
    dups = d["raw_pairs"] - d["unique_pairs"]
    ms = d["execution_ns"] / 1e6
    p99 = d["input_p99_ns"] / 1e6
    tput = d["timed_inputs"] / (d["execution_ns"] / 1e9)
    bd = d["breakdown"]
    ins = bd["window_insert"]["total_ns"] / 1e6
    snap = bd["state_snapshot"]["total_ns"] / 1e6
    rb = bd["global_rebuild_build"]["total_ns"] / 1e6
    ivf_rb = bd["ivf_rebuild"]["total_ns"] / 1e6
    row = dict(
        tag=tag, dataset=Path(dataset).name, method=method, p=p, w=window_ms, th=threshold,
        exec_ms=round(ms, 2), tput=round(tput, 1), p99_ms=round(p99, 3),
        recall=round(R, 3), precision=round(P, 3), dups=dups,
        ins_ms=round(ins, 2), snap_ms=round(snap, 2), rb_ms=round(rb + ivf_rb, 2),
    )
    print(f"{tag:38s} | {ms:7.1f}ms | {tput:8.0f}/s | p99={p99:6.2f}ms | R={R:6.2f}% P={P:6.2f}% dup={dups} | ins={ins:6.1f} snap={snap:6.1f}", flush=True)
    return row

def all_9_methods(nlist=32, compact=1024, cparts=16, s3j_c=24):
    return [
        ("shared_bf",     dict(method="shared_bf")),
        ("shared_ivf",    dict(method="shared_ivf", ivf_nlist=nlist, ivf_nprobes=8)),
        ("shared_hnsw",   dict(method="shared_hnsw", hnsw_m=16, hnsw_efc=32, hnsw_efs=32)),
        ("cluster_exact", dict(method="cluster_bf", k=0, cluster_parts=cparts)),
        ("cluster_k2",    dict(method="cluster_bf", k=2, cluster_parts=cparts)),
        ("s3j",           dict(method="s3j", k=0, s3j_centroids=s3j_c, s3j_load_th=0.25)),
        ("vs_bf_pdx",     dict(method="vsjoin", global_type="bf", local_type="bf", layout="quantized", rebuild_count=128, local_shards=1)),
        ("vs_bf_ivfq",    dict(method="vsjoin", global_type="ivf", local_type="bf", layout="quantized", rebuild_count=128, compact_threshold=compact, local_shards=1, ivf_nlist=nlist, ivf_nprobes=8)),
        ("vs_adaptive",   dict(method="vsjoin", global_type="bf", local_type="bf", layout="adaptive", rebuild_count=128, compact_threshold=compact, local_shards=1)),
    ]

results = []

print("\n=== SUITE 1: WINDOW SIZE CROSSOVER (SIFT-12K, th=0.96, P=16) ===", flush=True)
for w in [10000, 30000, 60000, 120000]:
    for name, kw in all_9_methods(nlist=32, compact=1024, cparts=16, s3j_c=24):
        results.append(run_case(f"S1_w{w//10}_{name}", SIFT12K, p=16, threshold=0.96, window_ms=w, wm_period=512, **kw))

print("\n=== SUITE 2: LARGE WINDOW STEADY STATE (SIFT-25K, W=12K/side=24K active, th=0.96, P=16 & P=32) ===", flush=True)
for p_val in [16, 32]:
    for name, kw in all_9_methods(nlist=64, compact=2048, cparts=32, s3j_c=32):
        results.append(run_case(f"S2_sift25k_w12k_P{p_val}_{name}", SIFT25K, p=p_val, threshold=0.96, window_ms=120000, wm_period=512, **kw))

print("\n=== SUITE 3: LONG-STREAM CHURN (SIFT-25K, W=3K/side=8+ rollovers, wm=256, P=32) ===", flush=True)
for name, kw in all_9_methods(nlist=32, compact=1024, cparts=32, s3j_c=32):
    results.append(run_case(f"S3_churn_P32_{name}", SIFT25K, p=32, threshold=0.96, window_ms=30000, wm_period=256, **kw))

print("\n=== SUITE 4: SKEWED + CONCEPT-DRIFT HOTSPOT STREAM (skew_drift12k, W=6K, th=0.96, P=16) ===", flush=True)
for name, kw in all_9_methods(nlist=32, compact=1024, cparts=16, s3j_c=16):
    results.append(run_case(f"S4_skew_P16_{name}", SKEW12K, p=16, threshold=0.96, window_ms=60000, wm_period=512, **kw))

print("\n=== SUITE 5: MULTICORE SCALING P=1..32 (SIFT-12K, W=6K, th=0.96) ===", flush=True)
for p_val in [1, 4, 8, 16, 32]:
    for name, kw in all_9_methods(nlist=32, compact=1024, cparts=max(8, p_val), s3j_c=max(16, p_val)):
        results.append(run_case(f"S5_P{p_val}_{name}", SIFT12K, p=p_val, threshold=0.96, window_ms=60000, wm_period=512, **kw))

print("\n=== SUITE 6: HIGH-DIM 384D REAL NVD VULNERABILITY STREAMS (real3000 P=2/16/32 & real9000 P=16/32) ===", flush=True)
# Direct upgrade comparison vs original ICPP'26 BriskSnapshot demo (real3000, w=12800, th=0.95, P=2 -> P=16/32)
for p_val in [2, 16, 32]:
    for name, kw in all_9_methods(nlist=32, compact=1024, cparts=max(4, p_val), s3j_c=max(8, p_val)):
        results.append(run_case(f"S6_real3k_P{p_val}_{name}", REAL3K, p=p_val, threshold=0.95, window_ms=12800, wm_period=256, **kw))
for p_val in [16, 32]:
    for name, kw in all_9_methods(nlist=32, compact=1024, cparts=p_val, s3j_c=max(16, p_val)):
        results.append(run_case(f"S6_real9k_P{p_val}_{name}", REAL9K, p=p_val, threshold=0.95, window_ms=25600, wm_period=256, **kw))

out_summary = OUT_DIR / "stage6_4family_summary.json"
out_summary.write_text(json.dumps(results, indent=2))
print(f"\nDONE! Saved {len(results)} 4-family verified benchmark rows to {out_summary}", flush=True)

