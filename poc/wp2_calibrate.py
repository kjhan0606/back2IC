#!/usr/bin/env python
"""CIRCLE WP2 -- scale-dependent calibration layer, parameterized over an npz of z-scores.

Same honest LOO methodology as wp2_calibrate_n32.py, but reads an arbitrary
wp2_hybrid_n{N}.npz (keys Z_mean, Z_map). Every calibrated std is leave-one-object-out
(the factor for object i is fit on the OTHER objects), so nothing is tuned in-sample.

Usage:  python wp2_calibrate.py wp2_hybrid_n128.npz
"""
import os, sys, numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "wp2_hybrid_n128.npz"
d = np.load(path)
Zm, Zp = d["Z_mean"], d["Z_map"]
nobj, P = Zm.shape


def loo_global(Z):
    out = np.empty_like(Z)
    for i in range(Z.shape[0]):
        rest = np.delete(Z, i, axis=0)
        out[i] = Z[i] / np.sqrt((rest ** 2).mean())
    return out


def loo_perbin(Z):
    out = np.empty_like(Z)
    for i in range(Z.shape[0]):
        rest = np.delete(Z, i, axis=0)
        out[i] = Z[i] / np.sqrt((rest ** 2).mean(axis=0))
    return out


def report(tag, Z):
    cbin = np.sqrt((Z ** 2).mean(axis=0))
    r = np.corrcoef(np.arange(Z.shape[1]), cbin)[0, 1]
    print(f"\n=== {tag}  (n={Z.shape[0]} obj, P={Z.shape[1]} modes) ===")
    print(f"  baseline pooled std            : {Z.std():.3f}   (target 1.000)")
    print(f"  LOO global-factor pooled std   : {loo_global(Z).std():.3f}")
    print(f"  LOO per-bin-factor pooled std  : {loo_perbin(Z).std():.3f}")
    print(f"  in-sample per-bin scale c_k    : " + " ".join(f"{x:4.2f}" for x in cbin))
    print(f"  corr(c_k, k-index) = {r:+.2f}  "
          f"({'scale-dependent' if abs(r) > 0.4 else 'roughly flat'})")


print(f"[data] {path}  Z_mean{Zm.shape}")
print("\n################  POSTERIOR MEAN  ################")
report("MEAN  all objects", Zm)
if nobj > 4:
    worst = int(np.argmax(np.sqrt((Zm ** 2).mean(axis=1))))
    report(f"MEAN  drop worst obj{worst}", np.delete(Zm, worst, axis=0))
print("\n################  MAP (reference)  ################")
report("MAP   all objects", Zp)
