#!/usr/bin/env python
"""Direct 3-point correlation (bispectrum) in Fourier space, Scoccimarro FFT estimator.

For each k-shell i build delta_i(x)=IFFT[delta(k) W_i] and N_i(x)=IFFT[W_i].
Binned bispectrum of a triangle (i,j,l):
    B = sum_x delta_i delta_j delta_l / sum_x N_i N_j N_l
power per shell P_i = sum_x delta_i^2 / sum_x N_i^2 (same estimator),
reduced bispectrum Q = B / (P_i P_j + P_j P_l + P_l P_i).
A Gaussian field has B=Q=0 in expectation.

We measure the EQUILATERAL configuration B(k,k,k), Q(k) for:
  (A) the linear IC field delta_lin: true vs reconstructed posterior mean
      -> tests whether the recon preserves the Gaussianity of the seed.
  (B) the present-day field: D1=PMWD(s_true) vs D2=PMWD(s_hat)
      -> tests whether the recon reproduces the nonlinear 3-pt function.
12 objects averaged. English-label PDF figures -> overleaf_project/.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wp2_hybrid_scalable import build_world, load_test
from pmwd import linear_modes

N = 128; NCELL = N**3; BOX = N*4.0
OUT = "/home/kjhan/BACKUP/CIRCLE/overleaf_project"
conf, cosmo, _, _ = build_world(N)

# full-grid k magnitudes
kf = 2*np.pi/BOX; kny = np.pi*N/BOX
kx = 2*np.pi*np.fft.fftfreq(N, d=BOX/N)
KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
kmag = np.sqrt(KX**2+KY**2+KZ**2)

NB = 14
edges = np.linspace(kf*0.5, kny, NB+1)
kcen = 0.5*(edges[1:]+edges[:-1])

# precompute shell geometry (N_i field, pair/triple denominators) once
masks = [((kmag >= edges[i]) & (kmag < edges[i+1])) for i in range(NB)]
Nfields = [np.fft.ifftn(m.astype(np.float64)).real for m in masks]
den2 = np.array([(Ni**2).sum() for Ni in Nfields])
den3 = np.array([(Ni**3).sum() for Ni in Nfields])

def shell_deltas(field):
    dk = np.fft.fftn(np.asarray(field).reshape(N, N, N))
    return [np.fft.ifftn(dk*m).real for m in masks]

def equilateral(field):
    """return P(k) and equilateral B(k), Q(k)."""
    dl = shell_deltas(field)
    P = np.array([(dl[i]**2).sum()/den2[i] for i in range(NB)])
    B = np.array([(dl[i]**3).sum()/den3[i] for i in range(NB)])
    Q = B/(3.0*P**2)
    return P, B, Q

def od(flat):
    a = np.asarray(flat, np.float64); return a/a.mean()-1.0

def dlin(s):
    return np.asarray(linear_modes(jnp.asarray(np.asarray(s, np.float64).reshape(N,N,N)),
                                   cosmo, conf, real=True))

# data
s_true_all, _, _, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz"); objs = list(npz["obj_idx"])

ic_Bt, ic_Bh, ic_Qt, ic_Qh = [], [], [], []
fd_Bt, fd_Bh = [], []
for o in objs:
    row = objs.index(o)
    # (A) IC linear field
    _, Bt, Qt = equilateral(dlin(s_true_all[o]))
    _, Bh, Qh = equilateral(dlin(npz["s_mean"][row]))
    ic_Bt.append(Bt); ic_Bh.append(Bh); ic_Qt.append(Qt); ic_Qh.append(Qh)
    # (B) present-day field (overdensity)
    _, B1, _ = equilateral(od(npz["d_clean"][row]))
    _, B2, _ = equilateral(od(npz["d_mean"][row]))
    fd_Bt.append(B1); fd_Bh.append(B2)
    print(f"[obj {o:2d}] done", flush=True)
ic_Bt=np.array(ic_Bt); ic_Bh=np.array(ic_Bh); ic_Qt=np.array(ic_Qt); ic_Qh=np.array(ic_Qh)
fd_Bt=np.array(fd_Bt); fd_Bh=np.array(fd_Bh)

np.savez(f"data128/wp2_bispectrum_e1.npz", kcen=kcen,
         ic_Bt=ic_Bt, ic_Bh=ic_Bh, ic_Qt=ic_Qt, ic_Qh=ic_Qh,
         fd_Bt=fd_Bt, fd_Bh=fd_Bh)

def band(a): return a.mean(0), a.std(0)/np.sqrt(a.shape[0])

# ---- Figure 1: IC equilateral reduced bispectrum Q(k), true vs recon ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
m,s = band(ic_Qt); ax[0].fill_between(kcen, m-s, m+s, color="C0", alpha=.25)
ax[0].plot(kcen, m, "C0-o", ms=3, label=r"true $\delta_{\rm lin}(s_{\rm true})$")
m,s = band(ic_Qh); ax[0].fill_between(kcen, m-s, m+s, color="C3", alpha=.25)
ax[0].plot(kcen, m, "C3-s", ms=3, label=r"recon $\delta_{\rm lin}(\hat s)$")
ax[0].axhline(0, ls="--", c="k", lw=1)
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[0].set_ylabel(r"reduced bispectrum $Q(k,k,k)$")
ax[0].set_title("(a) IC equilateral reduced bispectrum"); ax[0].legend()
ax[0].grid(alpha=.3, which="both")
m,s = band(ic_Bt); ax[1].fill_between(kcen, m-s, m+s, color="C0", alpha=.25)
ax[1].plot(kcen, m, "C0-o", ms=3, label="true")
m,s = band(ic_Bh); ax[1].fill_between(kcen, m-s, m+s, color="C3", alpha=.25)
ax[1].plot(kcen, m, "C3-s", ms=3, label="recon")
ax[1].axhline(0, ls="--", c="k", lw=1)
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[1].set_ylabel(r"$B(k,k,k)$ (consistent units)")
ax[1].set_title("(b) IC equilateral bispectrum"); ax[1].legend()
ax[1].grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ic_bispectrum.pdf"); plt.close(fig)
print("saved fig_ic_bispectrum.pdf")

# ---- Figure 2: present-day field equilateral bispectrum, D1 vs D2 ----
fig, ax = plt.subplots(figsize=(7.2, 5.2))
m,s = band(fd_Bt); ax.fill_between(kcen, m-s, m+s, color="C0", alpha=.25)
ax.plot(kcen, m, "C0-o", ms=4, label=r"$D_1={\rm PMWD}(s_{\rm true})$")
m,s = band(fd_Bh); ax.fill_between(kcen, m-s, m+s, color="C3", alpha=.25)
ax.plot(kcen, m, "C3-s", ms=4, label=r"$D_2={\rm PMWD}(\hat s)$")
ax.set_xscale("log"); ax.set_yscale("symlog")
ax.set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$"); ax.set_ylabel(r"$B(k,k,k)$ (consistent units)")
ax.set_title("Present-day equilateral bispectrum: re-evolved vs truth")
ax.legend(); ax.grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_final_bispectrum.pdf"); plt.close(fig)
print("saved fig_final_bispectrum.pdf")

# numbers
print("\nIC Q recon (mean over k): %.4f ; true: %.4f" % (ic_Qh.mean(), ic_Qt.mean()))
print("present-day B ratio recon/true (mean): %.3f" % (np.nanmean(fd_Bh)/np.nanmean(fd_Bt)))
