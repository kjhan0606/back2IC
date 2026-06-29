#!/usr/bin/env python
"""Compare annealed-Langevin calibration across P(k)-penalty strengths (lambda sweep).
Loads several wp2_diff_n32_*.npz (each has Z_mean[NOBJ,P]) and prints, per lambda:
pooled raw low-k std(z), LOO-rescaled low-k std(z), and per-object scatter."""
import sys, numpy as np

LOWK = 6  # lowest-k modes

def loo_std(Z):                       # single global LOO rescale, low-k modes
    z = Z[:, :LOWK]
    nobj = z.shape[0]
    resc = []
    for o in range(nobj):
        others = np.delete(z, o, 0)
        f = others.std() + 1e-12      # rescale factor from the OTHER objects
        resc.append(z[o] / f)
    return np.std(np.concatenate(resc))

def per_obj(Z):                       # per-object low-k std(z)
    return Z[:, :LOWK].std(axis=1)

runs = []  # (label, path)
for a in sys.argv[1:]:
    label, path = a.split("=", 1)
    runs.append((label, path))

print(f"{'lambda':>8} {'rawlowk':>8} {'LOOlowk':>8} {'perobj_mean':>12} "
      f"{'perobj_std':>11} {'min':>5} {'max':>5}")
print("-" * 64)
for label, path in runs:
    try:
        Z = np.atleast_2d(np.load(path)["Z_mean"])
    except Exception as e:
        print(f"{label:>8}  MISSING ({e})"); continue
    raw = Z[:, :LOWK].std()
    loo = loo_std(Z)
    po = per_obj(Z)
    print(f"{label:>8} {raw:8.3f} {loo:8.3f} {po.mean():12.3f} "
          f"{po.std():11.3f} {po.min():5.2f} {po.max():5.2f}")
print("\nstd(z): 1.0=calibrated. perobj_std = object-to-object scatter (want small).")
print("raw=pooled un-rescaled; LOO=leave-one-out global rescale (out-of-sample).")
