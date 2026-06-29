#!/usr/bin/env python
"""Does per-band transfer rescaling of s_hat recover low-k? Honest test.

Apply delta_hat(k) -> delta_hat(k) * sqrt(P_true/P_hat) (forces P to match),
then re-measure P_hat (should == P_true) and r(k) (should be UNCHANGED).
Multiplying each Fourier bin by a real positive scalar cancels in
r = <d_t d_h*>/sqrt(P_t P_h) -> r is mathematically invariant. Confirm numerically.
Also report the Wiener-optimal gain (T_eff=r) and recoverable variance fraction r^2.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax.numpy as jnp
from wp2_hybrid_scalable import build_world, load_test
from pmwd import linear_modes

N = 128; NCELL = N**3; BOX = N*4.0
conf, cosmo, _, _ = build_world(N)
dx = BOX/N
kx = 2*np.pi*np.fft.fftfreq(N, d=dx); kz = 2*np.pi*np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
kk = np.sqrt(KX**2+KY**2+KZ**2); kf = 2*np.pi/BOX; kny = np.pi/dx
bins = np.arange(0.5*kf, kny, kf); m = kk > 0
idxf = np.digitize(kk, bins)            # full-grid bin index (for rescaling)
idx = np.digitize(kk[m], bins); V = BOX**3; cv = dx**3

def spec(d):
    return np.fft.rfftn(d)*cv

def binned(P):
    out = []
    for b in range(1, len(bins)):
        sel = idx == b
        out.append(P[m][sel].mean() if sel.sum() else np.nan)
    return np.array(out)

def kc_of():
    out = []
    for b in range(1, len(bins)):
        sel = idx == b
        out.append(kk[m][sel].mean() if sel.sum() else np.nan)
    return np.array(out)

def dlin(s):
    return np.asarray(linear_modes(jnp.asarray(np.asarray(s, np.float64).reshape(N,N,N)),
                                   cosmo, conf, real=True))

s_true_all, _, _, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz"); objs = list(npz["obj_idx"])
kc = kc_of()

r_pre, r_post, T_pre = [], [], []
for o in objs:
    row = objs.index(o)
    ft = spec(dlin(s_true_all[o]))
    fh = spec(dlin(npz["s_mean"][row]))
    Pt = (np.abs(ft)**2)/V; Ph = (np.abs(fh)**2)/V
    Px = (ft*np.conj(fh)).real/V
    pt = binned(Pt); ph = binned(Ph); px = binned(Px)
    r_pre.append(px/np.sqrt(pt*ph)); T_pre.append(np.sqrt(ph/pt))
    # ---- apply per-bin transfer correction to fh: multiply by sqrt(Pt/Ph) ----
    gain = np.ones(len(bins)+1)
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum():
            ratio = pt[b-1]/ph[b-1]
            gain[b] = np.sqrt(ratio) if ratio > 0 else 1.0
    G = gain[idxf]                       # full-grid gain map
    fh2 = fh * G
    Ph2 = (np.abs(fh2)**2)/V; Px2 = (ft*np.conj(fh2)).real/V
    ph2 = binned(Ph2); px2 = binned(Px2)
    r_post.append(px2/np.sqrt(pt*ph2))
r_pre = np.array(r_pre).mean(0); r_post = np.array(r_post).mean(0); T_pre = np.array(T_pre).mean(0)

def band(arr, lo, hi):
    sel = (kc >= lo) & (kc < hi) & np.isfinite(arr)
    return arr[sel].mean()
print(f"{'band':14s} {'T_pre':>7} {'r_pre':>7} {'r_post':>7} {'r^2(recover frac)':>18}")
for nm, lo, hi in [("low k<0.05",0,0.05),("0.05-0.1",0.05,0.1),
                   ("mid 0.1-0.3",0.1,0.3),("high k>0.3",0.3,kny)]:
    rp = band(r_pre,lo,hi)
    print(f"{nm:14s} {band(T_pre,lo,hi):7.3f} {rp:7.3f} {band(r_post,lo,hi):7.3f} {rp**2:18.3f}")
print(f"\nmax |r_post - r_pre| over all bins = {np.nanmax(np.abs(r_post-r_pre)):.2e}  (== 0 => scaling cannot change r)")
