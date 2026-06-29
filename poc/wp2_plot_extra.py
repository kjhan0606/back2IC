#!/usr/bin/env python
"""Make publication figures from precomputed bispectrum + PM-score npz.
Fixes the reduced-bispectrum normalization: Q_phys = Q_est * N^3, and
B_phys = B_est * cell_vol^3 / V  (Mpc^6). English labels, vector PDF.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 128; BOX = N*4.0; V = BOX**3; cell = (BOX/N)**3
OUT = "/home/kjhan/BACKUP/CIRCLE/overleaf_project"

d = np.load("data128/wp2_bispectrum_e1.npz")
k = d["kcen"]
nobj = d["ic_Bt"].shape[0]
sem = lambda a: a.std(0)/np.sqrt(nobj)

# physical units
Bfac = cell**3 / V          # B_est -> Mpc^6
Qfac = N**3                 # Q_est -> dimensionless reduced bispectrum
icBt, icBh = d["ic_Bt"]*Bfac, d["ic_Bh"]*Bfac
icQt, icQh = d["ic_Qt"]*Qfac, d["ic_Qh"]*Qfac
fdBt, fdBh = d["fd_Bt"]*Bfac, d["fd_Bh"]*Bfac

# ---- Fig 1: IC equilateral bispectrum + reduced bispectrum ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
m,s = icBt.mean(0), sem(icBt); ax[0].fill_between(k, m-s, m+s, color="C0", alpha=.25)
ax[0].plot(k, m, "C0-o", ms=3, label=r"true $\delta_{\rm lin}(s_{\rm true})$")
m,s = icBh.mean(0), sem(icBh); ax[0].fill_between(k, m-s, m+s, color="C3", alpha=.25)
ax[0].plot(k, m, "C3-s", ms=3, label=r"recon $\delta_{\rm lin}(\hat s)$")
ax[0].axhline(0, ls="--", c="k", lw=1)
ax[0].set_xscale("log"); ax[0].set_yscale("symlog", linthresh=1e5)
ax[0].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$"); ax[0].set_ylabel(r"$B(k,k,k)\ [{\rm Mpc}^6]$")
ax[0].set_title("(a) IC equilateral bispectrum"); ax[0].legend(); ax[0].grid(alpha=.3, which="both")

m,s = icQt.mean(0), sem(icQt); ax[1].fill_between(k, m-s, m+s, color="C0", alpha=.25)
ax[1].plot(k, m, "C0-o", ms=3, label="true")
m,s = icQh.mean(0), sem(icQh); ax[1].fill_between(k, m-s, m+s, color="C3", alpha=.25)
ax[1].plot(k, m, "C3-s", ms=3, label="recon")
ax[1].axhline(0, ls="--", c="k", lw=1)
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[1].set_ylabel(r"reduced bispectrum $Q(k,k,k)$")
ax[1].set_title("(b) IC reduced bispectrum"); ax[1].legend(); ax[1].grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ic_bispectrum.pdf"); plt.close(fig)
print("saved fig_ic_bispectrum.pdf")

# ---- Fig 2: present-day equilateral bispectrum, D1 vs D2 ----
fig, ax = plt.subplots(figsize=(7.2, 5.2))
m,s = fdBt.mean(0), sem(fdBt); ax.fill_between(k, m-s, m+s, color="C0", alpha=.25)
ax.plot(k, m, "C0-o", ms=4, label=r"$D_1={\rm PMWD}(s_{\rm true})$")
m,s = fdBh.mean(0), sem(fdBh); ax.fill_between(k, m-s, m+s, color="C3", alpha=.25)
ax.plot(k, m, "C3-s", ms=4, label=r"$D_2={\rm PMWD}(\hat s)$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$"); ax.set_ylabel(r"$B(k,k,k)\ [{\rm Mpc}^6]$")
ax.set_title("Present-day equilateral bispectrum: re-evolved vs truth")
ax.legend(); ax.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_final_bispectrum.pdf"); plt.close(fig)
print("saved fig_final_bispectrum.pdf")

# ---- Fig 3: real-space box-smoothed cross-correlation r(R) ----
pm = np.load("data128/wp2_pmscore_n128_e1.npz")
scales = pm["smooth_scales"].astype(float)*4.0     # cells -> Mpc
sx = pm["smooth_xcorr"]                              # (12,6)
fig, ax = plt.subplots(figsize=(7.0, 5.0))
m,s = sx.mean(0), sx.std(0)
ax.errorbar(scales, m, yerr=s, fmt="C2-o", capsize=3, ms=5)
ax.axhline(0.8, ls=":", c="0.5"); ax.axhline(0.9, ls=":", c="0.5")
ax.set_xscale("log"); ax.set_ylim(0, 1.0)
ax.set_xlabel(r"top-hat smoothing scale $R\ [{\rm Mpc}]$")
ax.set_ylabel(r"cross-correlation $r$ of $D_1$ and $D_2$")
ax.set_title("Real-space box-smoothed cross-correlation (present-day)")
ax.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_smooth_xcorr.pdf"); plt.close(fig)
print("saved fig_smooth_xcorr.pdf")

# numbers for the text
print("\n[IC] reduced bispectrum Q (mean over mid-k bins 2..7):")
print("   true  = %+.3f ; recon = %+.3f" % (icQt[:,2:8].mean(), icQh[:,2:8].mean()))
print("[IC] B significance (recon mean / true sem) per k:")
print("  ", np.round(icBh.mean(0)/ (icBt.std(0)/np.sqrt(nobj)+1e-30),1))
print("[present-day] B recon/true ratio per k:", np.round(fdBh.mean(0)/fdBt.mean(0),2))
print("[smooth xcorr] r at R(Mpc)=", np.round(scales,0), "->", np.round(sx.mean(0),2))
