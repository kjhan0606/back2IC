#!/usr/bin/env python
"""Merge sharded wp2_hybrid_n{N}_*.npz (parallel-GPU object shards) into one
wp2_hybrid_n{N}.npz, ordered by global test-object index.

Usage:  python wp2_merge_shards.py 128 wp2_hybrid_n128_g*.npz
"""
import sys, glob, numpy as np

N = int(sys.argv[1])
pats = sys.argv[2:] or [f"wp2_hybrid_n{N}_*.npz"]
files = sorted({f for p in pats for f in glob.glob(p)})
if not files:
    raise SystemExit(f"no shards match {pats}")

rows = []  # (obj_idx, z_mean, z_map, acc)
for f in files:
    d = np.load(f)
    idx = d["obj_idx"] if "obj_idx" in d else np.arange(d["Z_mean"].shape[0])
    for j, oi in enumerate(idx):
        rows.append((int(oi), d["Z_mean"][j], d["Z_map"][j], float(d["accs"][j])))
    print(f"[shard] {f}: obj {list(map(int, idx))}")

rows.sort(key=lambda r: r[0])
Z_mean = np.array([r[1] for r in rows])
Z_map = np.array([r[2] for r in rows])
accs = np.array([r[3] for r in rows])
obj_idx = np.array([r[0] for r in rows])
out = f"wp2_hybrid_n{N}.npz"
np.savez(out, Z_mean=Z_mean, Z_map=Z_map, accs=accs, obj_idx=obj_idx)
print(f"[merged] {len(rows)} objects {list(obj_idx)} -> {out}  "
      f"pooled std(z_mean)={Z_mean.std():.3f} std(z_map)={Z_map.std():.3f} "
      f"mean_acc={accs.mean():.2f}")
