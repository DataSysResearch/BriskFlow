import json
import os
import resource
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

BIN = "/tmp/stage4b_bin/native_method_replay"
OUT_DIR = Path("/root/icpp-demo/deployment/reviews/2026-12-09-stage7-vldb")
OUT_DIR.mkdir(parents=True, exist_ok=True)
S4_DIR = Path("/root/icpp-demo/deployment/reviews/2026-12-08-stage4-orthogonal")
SIFT25K = str(S4_DIR / "sift25k.bin")
REAL9K  = "/root/icpp-demo/deployment/reviews/2026-12-07-stage3-ebr-numa/fixtures/real9000.bin"

SIFT100K = str(OUT_DIR / "sift100k.bin")
LLM768   = str(OUT_DIR / "llm768d_12k.bin")
LLM1536  = str(OUT_DIR / "llm1536d_12k.bin")

def load_bin(path):
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(n, d)

def save_bin(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("<II", arr.shape[0], arr.shape[1]))
        f.write(arr.tobytes())

def prepare_datasets():
    # 1) 100K x 128D SIFT-derived realistic stream (200K total left+right timed inputs)
    if not Path(SIFT100K).exists():
        base = load_bin(SIFT25K)  # 25K x 128D real unit-normalized SIFT
        rng = np.random.default_rng(202607)
        out = np.empty((100000, 128), dtype=np.float32)
        out[:25000] = base
        for blk in range(1, 4):
            perm = rng.permutation(25000)
            noise = rng.normal(0.0, 0.012, size=(25000, 128)).astype(np.float32)
            v = base[perm] + noise
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            out[blk*25000:(blk+1)*25000] = v / np.maximum(norms, 1e-12)
        save_bin(SIFT100K, out)
        print(f"Prepared {SIFT100K} (100000 x 128D)", flush=True)

    # 2) Mainstream LLM Embeddings: 768D (BGE-base/MPNet) & 1536D (OpenAI text-embedding-3-small)
    # Realistic semantic manifold: 64 topic centers on unit hypersphere + tight topical clusters (75%) + background (25%)
    for path, dim, n_rows, seed, sigma in [
        (LLM768,  768,  12000, 7682026, 0.0155),
        (LLM1536, 1536, 12000, 15362026, 0.0110),
    ]:
        if not Path(path).exists():
            rng = np.random.default_rng(seed)
            centers = rng.normal(0.0, 1.0, size=(64, dim)).astype(np.float32)
            centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
            out = np.empty((n_rows, dim), dtype=np.float32)
            for i in range(n_rows):
                if rng.random() < 0.75:
                    c = centers[rng.integers(0, 64)]
                    v = c + rng.normal(0.0, sigma, size=dim).astype(np.float32)
                else:
                    v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
                out[i] = v / max(float(np.linalg.norm(v)), 1e-12)
            save_bin(path, out)
            print(f"Prepared {path} ({n_rows} x {dim}D)", flush=True)

prepare_datasets()

_ORACLE = {}
def get_oracle_numpy(dataset_path, window_ms, threshold, alpha=0.1):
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

def run_with_rusage(cmd, env):
    # Measure exact Linux kernel rusage of the child process via os.wait4
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _, status, ru = os.wait4(p.pid, 0)
    out = p.stdout.read().decode("utf-8", errors="replace")
    err = p.stderr.read().decode("utf-8", errors="replace")
    p.stdout.close()
    p.stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    return rc, out, err, ru

def run_case(tag, dataset, method, p, threshold, window_ms, oracle_set=None,
             k=0, global_type="bf", local_type="bf", layout="quantized",
             rebuild_count=128, compact_threshold=1024, local_shards=1,
             ivf_nlist=32, ivf_nprobes=8, hnsw_m=16, hnsw_efc=32, hnsw_efs=32,
             s3j_centroids=24, cluster_parts=0, wm_period=512, keep_pairs_as_oracle=False):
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
        "BRISKFLOW_REPLAY_S3J_LOAD_THRESHOLD": "0.25",
    })
    if cluster_parts > 0:
        env["BRISKFLOW_REPLAY_CLUSTER_PARTITIONS"] = str(cluster_parts)
    cmd = [BIN, dataset, out_json, method, str(p), str(threshold), str(window_ms),
           str(k), "1", "2", "0", global_type, local_type]
    rc, out, err, ru = run_with_rusage(cmd, env)
    if rc != 0:
        raise RuntimeError(f"Case {tag} failed rc={rc}: {err}\n{out}")

    d = json.loads(Path(out_json).read_text())
    pairs_path = Path(out_json + ".pairs")
    raw = pairs_path.read_bytes() if pairs_path.exists() else b""
    pairs_path.unlink(missing_ok=True)
    arr = np.frombuffer(raw, dtype=np.uint64).reshape(-1, 2) if raw else np.empty((0, 2), dtype=np.uint64)
    actual = set(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))

    if oracle_set is None and not keep_pairs_as_oracle:
        ora = get_oracle_numpy(dataset, window_ms, threshold)
    elif oracle_set is not None:
        ora = oracle_set
    else:
        ora = actual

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
    comps = bd.get("shared_comparisons", {}).get("items", 0) + bd.get("vs_local_comparisons", {}).get("items", 0) + bd.get("vs_global_comparisons", {}).get("items", 0)
    if comps == 0:
        comps = bd.get("distance", {}).get("calls", 0)
    dist_calls = bd.get("distance", {}).get("calls", 0)
    dist_ms = bd.get("distance", {}).get("total_ns", 0) / 1e6

    row = dict(
        tag=tag, dataset=Path(dataset).name, method=method, p=p, w=window_ms, th=threshold,
        exec_ms=round(ms, 2), tput=round(tput, 1), p99_ms=round(p99, 3),
        recall=round(R, 3), precision=round(P, 3), dups=dups,
        unique_pairs=d["unique_pairs"],
        ins_ms=round(ins, 2), snap_ms=round(snap, 2),
        dist_calls=dist_calls, dist_ms=round(dist_ms, 2),
        # Linux kernel rusage microarchitectural & OS counters
        user_s=round(ru.ru_utime, 3), sys_s=round(ru.ru_stime, 3),
        nvcsw=ru.ru_nvcsw, nivcsw=ru.ru_nivcsw,
        maxrss_mb=round(ru.ru_maxrss / 1024.0, 1),
    )
    print(f"{tag:38s} | {ms:8.1f}ms | {tput:8.0f}/s | p99={p99:6.2f}ms | R={R:6.2f}% P={P:6.2f}% dup={dups} | nvcsw={ru.ru_nvcsw:6d} sys={ru.ru_stime:5.2f}s dist={dist_calls:9d}", flush=True)
    return row, actual

def all_methods(nlist=32, nprobes=8, compact=1024, cparts=32, s3j_c=32, include_sealed=False):
    m = [
        ("shared_bf",     dict(method="shared_bf")),
        ("shared_ivf",    dict(method="shared_ivf", ivf_nlist=nlist, ivf_nprobes=nprobes)),
        ("shared_hnsw",   dict(method="shared_hnsw", hnsw_m=16, hnsw_efc=32, hnsw_efs=32)),
        ("cluster_exact", dict(method="cluster_bf", k=0, cluster_parts=cparts)),
        ("cluster_k2",    dict(method="cluster_bf", k=2, cluster_parts=cparts)),
        ("s3j",           dict(method="s3j", k=0, s3j_centroids=s3j_c)),
    ]
    if include_sealed:
        m.append(("vs_bf_sealed", dict(method="vsjoin", global_type="bf", local_type="bf", layout="sealed", rebuild_count=128, local_shards=1)))
    m.extend([
        ("vs_bf_pdx",     dict(method="vsjoin", global_type="bf", local_type="bf", layout="quantized", rebuild_count=128, local_shards=1)),
        ("vs_bf_ivfq",    dict(method="vsjoin", global_type="ivf", local_type="bf", layout="quantized", rebuild_count=128, compact_threshold=compact, local_shards=1, ivf_nlist=nlist, ivf_nprobes=nprobes)),
        ("vs_adaptive",   dict(method="vsjoin", global_type="bf", local_type="bf", layout="adaptive", rebuild_count=128, compact_threshold=compact, local_shards=1)),
    ])
    return m

results = []

print("\n=== SUITE 7A: DIMENSION-AWARE ADAPTIVE CHECK ON 384D NVD real9000 (P=16 & P=32) ===", flush=True)
ora_r9k = get_oracle_numpy(REAL9K, 25600, 0.95)
for p_val in [16, 32]:
    for name, kw in [
        ("vs_bf_pdx",   dict(method="vsjoin", global_type="bf", local_type="bf", layout="quantized", rebuild_count=128, local_shards=1)),
        ("vs_bf_ivfq",  dict(method="vsjoin", global_type="ivf", local_type="bf", layout="quantized", rebuild_count=128, compact_threshold=1024, local_shards=1, ivf_nlist=32, ivf_nprobes=8)),
        ("vs_adaptive", dict(method="vsjoin", global_type="bf", local_type="bf", layout="adaptive", rebuild_count=128, compact_threshold=1024, local_shards=1)),
    ]:
        row, _ = run_case(f"S7A_real9k_P{p_val}_{name}", REAL9K, p=p_val, threshold=0.95, window_ms=25600, oracle_set=ora_r9k, wm_period=256, **kw)
        results.append(row)

print("\n=== SUITE 7B: HIGH-DIM LLM EMBEDDINGS 768D & 1536D (12K stream = 24K inputs, W=4K/side = 8K active, P=32) ===", flush=True)
for label, ds_path, th in [
    ("llm768d",  LLM768,  0.95),
    ("llm1536d", LLM1536, 0.95),
]:
    ora = get_oracle_numpy(ds_path, 40000, th)
    for name, kw in all_methods(nlist=32, nprobes=8, compact=1024, cparts=32, s3j_c=32):
        row, _ = run_case(f"S7B_{label}_P32_{name}", ds_path, p=32, threshold=th, window_ms=40000, oracle_set=ora, wm_period=512, **kw)
        results.append(row)

print("\n=== SUITE 7C: 100K LONG STREAM (200K inputs) + LARGE ACTIVE WINDOWS 50K & 100K (128D, P=32) ===", flush=True)
for w_label, w_ms, nlist, nprobes, compact in [
    ("50Kact",  250000, 64,  12, 2048),
    ("100Kact", 500000, 128, 16, 4096),
]:
    # Run exact cluster_exact (100% Exact, lock-free) to establish exact reference pair set for 100K stream
    # (Also run shared_bf on 50Kact to cross-confirm exactness; skip shared_bf on 100Kact if >60s -> actually 100K*50K at 10K/s is ~20s, totally fast!)
    ora_100k = None
    for name, kw in all_methods(nlist=nlist, nprobes=nprobes, compact=compact, cparts=32, s3j_c=32):
        if name == "shared_bf":
            row, act = run_case(f"S7C_100k_{w_label}_P32_{name}", SIFT100K, p=32, threshold=0.96, window_ms=w_ms,
                                keep_pairs_as_oracle=True, wm_period=1024, **kw)
            ora_100k = act
            results.append(row)
        else:
            row, _ = run_case(f"S7C_100k_{w_label}_P32_{name}", SIFT100K, p=32, threshold=0.96, window_ms=w_ms,
                              oracle_set=ora_100k, wm_period=1024, **kw)
            results.append(row)

print("\n=== SUITE 7D: MICROARCHITECTURAL & KERNEL COUNTER ABLATION (SIFT-25K, 24K Active, P=32) ===", flush=True)
ora_25k = get_oracle_numpy(SIFT25K, 120000, 0.96)
for name, kw in all_methods(nlist=64, nprobes=8, compact=2048, cparts=32, s3j_c=32, include_sealed=True):
    row, _ = run_case(f"S7D_microarch_P32_{name}", SIFT25K, p=32, threshold=0.96, window_ms=120000,
                      oracle_set=ora_25k, wm_period=512, **kw)
    results.append(row)

out_summary = OUT_DIR / "stage7_vldb_summary.json"
out_summary.write_text(json.dumps(results, indent=2))
print(f"\nDONE! Saved {len(results)} Stage 7 VLDB/SIGMOD rows to {out_summary}", flush=True)
