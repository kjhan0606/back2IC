#!/usr/bin/env python
"""CIRCLE WP2 -- scale-dependent calibration layer on the N=32 hybrid posterior.

The hybrid posterior MEAN at N=32 is unbiased but under-dispersed (pooled std of the
standardized residual z is ~1.5, not 1). This script learns a per-k-bin scale factor
c_k that rescales the reported posterior std so the calibrated residual z'=z/c_k has
unit variance. The honest question is whether such a correction GENERALIZES rather than
just fitting the same numbers it is measured on, so every reported calibrated std is
computed leave-one-object-out (the factor for object i is estimated from the OTHER
objects only). We compare a single global factor against per-bin factors, and report
with and without the obj6 outlier. No metric is tuned in-sample.
"""
import os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "wp2_hybrid_n32.npz"))
Zm, Zp = d["Z_mean"], d["Z_map"]          # (8, 12) standardized residuals
nobj, P = Zm.shape


def pooled_std(Z):
    return Z.std()


def loo_global(Z):
    """Held-out z after a single scalar factor fit on the other objects."""
    out = np.empty_like(Z)
    for i in range(Z.shape[0]):
        rest = np.delete(Z, i, axis=0)
        c = np.sqrt((rest ** 2).mean())   # one factor from all other obj x modes
        out[i] = Z[i] / c
    return out


def loo_perbin(Z):
    """Held-out z after a per-k-bin factor fit on the other objects."""
    out = np.empty_like(Z)
    for i in range(Z.shape[0]):
        rest = np.delete(Z, i, axis=0)
        c = np.sqrt((rest ** 2).mean(axis=0))   # one factor per mode (k)
        out[i] = Z[i] / c
    return out


def report(tag, Z):
    full_bin = np.sqrt((Z ** 2).mean(axis=0))   # in-sample per-bin factor (for shape)
    print(f"\n=== {tag}  (n={Z.shape[0]} obj, P={Z.shape[1]} modes) ===")
    print(f"  baseline pooled std            : {pooled_std(Z):.3f}   (target 1.000)")
    print(f"  LOO global-factor pooled std   : {pooled_std(loo_global(Z)):.3f}")
    print(f"  LOO per-bin-factor pooled std  : {pooled_std(loo_perbin(Z)):.3f}")
    print(f"  in-sample per-bin scale c_k (k ascending):")
    print("    " + " ".join(f"{x:4.2f}" for x in full_bin))
    # is the under-dispersion scale-dependent? correlation of c_k with k index
    kidx = np.arange(Z.shape[1])
    r = np.corrcoef(kidx, full_bin)[0, 1]
    print(f"  corr(c_k, k-index) = {r:+.2f}  "
          f"({'scale-dependent' if abs(r) > 0.4 else 'roughly flat'})")


print(f"[data] {os.path.join(HERE,'wp2_hybrid_n32.npz')}  Z_mean{Zm.shape}")

print("\n################  POSTERIOR MEAN  ################")
report("MEAN  all objects", Zm)
report("MEAN  drop obj6 (outlier)", np.delete(Zm, 6, axis=0))

print("\n################  MAP (reference)  ################")
report("MAP   all objects", Zp)
report("MAP   drop obj6 (outlier)", np.delete(Zp, 6, axis=0))

# ---- figure: per-bin factor + calibrated histogram (drop-obj6 MEAN) ----
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

Zm6 = np.delete(Zm, 6, axis=0)
cal = loo_global(Zm6)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].bar(np.arange(P), np.sqrt((Zm ** 2).mean(0)), 0.4, label="all obj", color="C0")
ax[0].bar(np.arange(P) + 0.4, np.sqrt((Zm6 ** 2).mean(0)), 0.4,
          label="drop obj6", color="C2")
ax[0].axhline(1, ls=":", c="k")
ax[0].set_xlabel("mode (k ascending)"); ax[0].set_ylabel("per-bin scale $c_k$")
ax[0].set_title("Under-dispersion vs scale"); ax[0].legend(fontsize=8)
bins = np.linspace(-4, 4, 25); xx = np.linspace(-4, 4, 200)
ax[1].hist(Zm6.ravel(), bins=bins, density=True, alpha=0.5, color="C3",
           label=f"raw (std {Zm6.std():.2f})")
ax[1].hist(cal.ravel(), bins=bins, density=True, alpha=0.5, color="C0",
           label=f"LOO calibrated (std {cal.std():.2f})")
ax[1].plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), "k--", label="N(0,1)")
ax[1].set_xlabel("standardized residual z"); ax[1].legend(fontsize=8)
ax[1].set_title("MEAN, obj6 dropped: raw vs calibrated")
fig.tight_layout()
out = os.path.join(HERE, "wp2_calibrate_n32.png")
fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")
