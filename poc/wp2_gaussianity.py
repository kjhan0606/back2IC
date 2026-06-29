#!/usr/bin/env python
"""Gaussianity check: 3rd (skewness) & 4th (excess kurtosis) connected moments.

True IC = linear_modes(white noise) is GAUSSIAN -> skew=0, exc-kurt=0 (up to
finite-volume scatter). Test whether the reconstructed IC (score-net posterior
MEAN s_hat) preserves this. Compute on both the white-noise param s and the
linear density delta_lin. 12 objects, report mean +- std.

HONEST caveat: s_hat is the posterior MEAN (a smoothed/Wiener estimator), not a
single fair sample; mild deviations are expected. A pure realization test needs
individual samples (not saved here).
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax.numpy as jnp
from wp2_hybrid_scalable import build_world, load_test
from pmwd import linear_modes

N = 128; NCELL = N**3
conf, cosmo, _, _ = build_world(N)

def moments(x):
    x = np.asarray(x, np.float64).ravel()
    x = x - x.mean(); s = x.std()
    skew = (x**3).mean()/s**3
    exk = (x**4).mean()/s**4 - 3.0
    return skew, exk

def dlin(s):
    return np.asarray(linear_modes(jnp.asarray(np.asarray(s, np.float64).reshape(N,N,N)),
                                   cosmo, conf, real=True))

s_true_all, _, _, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz"); objs = list(npz["obj_idx"])

res = {k: [] for k in ["s_true","s_hat","dlin_true","dlin_hat"]}
for o in objs:
    row = objs.index(o)
    st = s_true_all[o]; sh = npz["s_mean"][row]
    res["s_true"].append(moments(st)); res["s_hat"].append(moments(sh))
    res["dlin_true"].append(moments(dlin(st))); res["dlin_hat"].append(moments(dlin(sh)))

print(f"{'field':12s} {'std(field)':>11} {'skewness':>20} {'excess kurtosis':>22}")
# also report std to expose the posterior-mean variance shrinkage
def stdof(arrs):
    return None
for key, label in [("s_true","s_true (WN)"),("s_hat","s_hat (mean)"),
                   ("dlin_true","δ_lin(s_true)"),("dlin_hat","δ_lin(s_hat)")]:
    a = np.array(res[key])
    sk = a[:,0]; ek = a[:,1]
    print(f"{label:12s} {'':>11} {sk.mean():+9.4f} ± {sk.std():.4f}   {ek.mean():+9.4f} ± {ek.std():.4f}")

# field std (variance shrinkage of the posterior mean)
print("\nfield std (per-object mean):")
for key, label in [("s_true","s_true"),("s_hat","s_hat")]:
    pass
sts_t = np.mean([np.asarray(s_true_all[o]).std() for o in objs])
sts_h = np.mean([np.asarray(npz["s_mean"][objs.index(o)]).std() for o in objs])
print(f"  s_true std = {sts_t:.3f}   s_hat std = {sts_h:.3f}   (mean shrinks variance: {sts_h/sts_t:.2f}x)")
