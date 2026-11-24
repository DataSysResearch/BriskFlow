"""Prepare deterministic audit fixtures from the existing real embedding cache."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
from sage.apps.sageflow_service_demo.embeddings import EmbeddingCache

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--include-real3000", action="store_true")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
events_path = args.dataset / "events.jsonl"
events = [json.loads(line) for line in events_path.read_text().splitlines()][:3000 if args.include_real3000 else 600]
cache = EmbeddingCache(args.dataset / "embeddings")
real = np.asarray([cache.get(event["event_id"]) for event in events], dtype="<f4")
rng = np.random.default_rng(42)
control = rng.normal(0, .02, (128, 16)).astype("<f4")
control[:, 0] += np.arange(128) % 8 * 2
manifest = {"source_events_sha256": hashlib.sha256(events_path.read_bytes()).hexdigest(),
            "embedding_metadata": cache.metadata, "fixtures": {}}
fixtures = [("control128", control), ("real96", real[:96]), ("real600", real[:600])]
if args.include_real3000:
    if len(real) < 3000:
        raise ValueError("The real3000 fixture requires 3000 cached events")
    fixtures.append(("real3000", real))
for name, values in fixtures:
    binary = struct.pack("<II", *values.shape) + values.tobytes()
    path = args.output / (name + ".bin")
    if path.exists() and path.read_bytes() != binary:
        raise ValueError(f"Existing fixture differs: {path}")
    path.write_bytes(binary)
    npy = args.output / (name + ".npy")
    if npy.exists() and not np.array_equal(np.load(npy), values):
        raise ValueError(f"Existing fixture differs: {npy}")
    if not npy.exists():
        np.save(npy, values)
    manifest["fixtures"][name] = {"shape": list(values.shape),
        "binary_sha256": hashlib.sha256(binary).hexdigest()}
(args.output / "prepare-manifest.json").write_text(json.dumps(manifest, indent=2))
print("Prepared/verified fixtures against the real cache.")
