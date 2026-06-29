#!/usr/bin/env python
"""
CIRCLE whitened field  ->  LagMUSIC white-noise file (gate-4 IC bridge).

CIRCLE's `s` is unit-variance white noise in pmwd's convention: pmwd does
delta_k = sqrt(P(k)) * s_k via linear_modes(s, cosmo, conf). LagMUSIC plays the
exact same role: with `disk_cached = yes` it READS wnoise_<level>.bin instead of
drawing from a seed (src/random.hh:458), then applies its own transfer function.
So feeding CIRCLE's `s` as the level-7 wnoise injects the *constrained* phases.

wnoise file format (confirmed from wnoise_0007.bin = 128^3*8 + 12 bytes, and
src/random.hh:688 "plane-major + 3-unsigned header"):
    [uint32 nx][uint32 ny][uint32 nz]  then  nx*ny*nz float64, C-order (x outer).

Usage:
    circle_to_music.py --field <s.npy|shard.npz> [--obj O] [--out wnoise_0007.bin]
      --field shard.npz --key s --obj 11   # true white noise of test object 11
      --field wp2_map_n128_g11_obj11.npy   # the calibrated MAP field instead
"""
import argparse, numpy as np

def load_field(path, key, obj, N):
    if path.endswith(".npz"):
        z = np.load(path)
        a = np.asarray(z[key])
    else:
        a = np.asarray(np.load(path))
    a = np.squeeze(a)
    if a.ndim == 4:                      # (nobj, N, N, N)
        if obj is None:
            raise SystemExit("4D array needs --obj")
        a = a[obj]
    if a.ndim == 1:                      # flat N^3
        a = a.reshape(N, N, N)
    if a.shape != (N, N, N):
        raise SystemExit(f"expected ({N},{N},{N}), got {a.shape}")
    return a.astype(np.float64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", required=True)
    ap.add_argument("--key", default="s")
    ap.add_argument("--obj", type=int, default=None)
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--out", default="wnoise_0007.bin")
    ap.add_argument("--standardize", action="store_true",
                    help="z-score the field to exactly unit variance (white noise "
                         "should already be ~unit; use only to enforce it)")
    a = ap.parse_args()

    s = load_field(a.field, a.key, a.obj, a.N)
    print(f"[field] {a.field} obj={a.obj} -> {s.shape}  mean={s.mean():.4f} "
          f"std={s.std():.4f}")
    if a.standardize:
        s = (s - s.mean()) / s.std()
        print(f"[standardize] -> mean={s.mean():.2e} std={s.std():.4f}")

    with open(a.out, "wb") as f:
        np.array([a.N, a.N, a.N], dtype=np.uint32).tofile(f)   # 3-unsigned header
        s.ravel(order="C").astype(np.float64).tofile(f)        # plane-major float64
    import os
    sz = os.path.getsize(a.out)
    print(f"[write] {a.out}  {sz} bytes (= {a.N}^3*8 + {sz-a.N**3*8} header)")

if __name__ == "__main__":
    main()
