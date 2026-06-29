#!/usr/bin/env python
"""Paper (JCAP) figures, English labels, vector PDF -> overleaf_project/.

(a) fig_ic_slabs.pdf   : input d_obs / output IC delta_lin(s_hat) / re-evolved PMWD(s_hat)
                         + truth reference row (representative object).
(b) fig_ic_pk.pdf      : IC P(k) true vs recon, transfer T(k), cross-correlation r(k).
(c) fig_ic_gauss.pdf   : one-point PDF of delta_lin (true vs recon) vs Gaussian (log-y),
                         showing the recon's higher-order (3rd/4th) departure from Gaussianity.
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

N = 128; NCELL = N**3; BOX = N*4.0; THICK = 16
OUT = "/home/kjhan/BACKUP/CIRCLE/overleaf_project"
conf, cosmo, _, _ = build_world(N)

# ---- k grid ----
dx = BOX/N
kx = 2*np.pi*np.fft.fftfreq(N, d=dx); kz = 2*np.pi*np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
kk = np.sqrt(KX**2+KY**2+KZ**2); kf = 2*np.pi/BOX; kny = np.pi/dx
bins = np.arange(0.5*kf, kny, kf); m = kk > 0
idx = np.digitize(kk[m], bins); V = BOX**3; cv = dx**3

def cross(d1, d2):
    f1 = np.fft.rfftn(d1)*cv; f2 = np.fft.rfftn(d2)*cv
    P1 = (np.abs(f1)**2)/V; P2 = (np.abs(f2)**2)/V; Px = (f1*np.conj(f2)).real/V
    kc, p1, p2, px = [], [], [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() < 1: continue
        kc.append(kk[m][sel].mean()); p1.append(P1[m][sel].mean())
        p2.append(P2[m][sel].mean()); px.append(Px[m][sel].mean())
    return map(np.array, (kc, p1, p2, px))

def dlin(s):
    return np.asarray(linear_modes(jnp.asarray(np.asarray(s, np.float64).reshape(N,N,N)),
                                   cosmo, conf, real=True))

def moments(x):
    x = np.asarray(x, np.float64).ravel(); x = x - x.mean(); s = x.std()
    return (x**3).mean()/s**3, (x**4).mean()/s**4 - 3.0

# ---- data ----
s_true_all, d_obs_all, _, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz"); objs = list(npz["obj_idx"])

# accumulate P(k), moments, pooled PDF samples
Pt, Ph, R, T = [], [], [], []
mt, mh = [], []
pdf_t, pdf_h = [], []
for o in objs:
    row = objs.index(o)
    dt = dlin(s_true_all[o]); dh = dlin(npz["s_mean"][row])
    kc, p1, p2, px = cross(dt, dh)
    Pt.append(p1); Ph.append(p2); R.append(px/np.sqrt(p1*p2)); T.append(np.sqrt(p2/p1))
    mt.append(moments(dt)); mh.append(moments(dh))
    pdf_t.append((dt.ravel()-dt.mean())/dt.std()); pdf_h.append((dh.ravel()-dh.mean())/dh.std())
Pt=np.array(Pt); Ph=np.array(Ph); R=np.array(R); T=np.array(T)
mt=np.array(mt); mh=np.array(mh)
skt,ekt = mt.mean(0); skh,ekh = mh.mean(0); ekh_s = mh[:,1].std(); skh_s = mh[:,0].std()
print(f"true  skew={skt:+.4f} exkurt={ekt:+.4f}")
print(f"recon skew={skh:+.4f}±{skh_s:.4f} exkurt={ekh:+.4f}±{ekh_s:.4f}")

# ====================== (b) IC P(k) + T + r ======================
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
ax[0].fill_between(kc, Pt.mean(0)-Pt.std(0), Pt.mean(0)+Pt.std(0), color="C0", alpha=.2)
ax[0].loglog(kc, Pt.mean(0), "C0-", lw=2, label=r"true  $\delta_{\rm lin}(s_{\rm true})$")
ax[0].fill_between(kc, Ph.mean(0)-Ph.std(0), Ph.mean(0)+Ph.std(0), color="C3", alpha=.2)
ax[0].loglog(kc, Ph.mean(0), "C3-", lw=2, label=r"recon $\delta_{\rm lin}(\hat{s})$")
ax[0].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$"); ax[0].set_ylabel(r"$P(k)\ [{\rm Mpc}^3]$")
ax[0].set_title("(a) IC power spectrum"); ax[0].legend(); ax[0].grid(alpha=.3, which="both")
ax[1].fill_between(kc, T.mean(0)-T.std(0), T.mean(0)+T.std(0), color="C2", alpha=.2)
ax[1].semilogx(kc, T.mean(0), "C2-", lw=2); ax[1].axhline(1, ls="--", c="k", lw=1)
ax[1].set_ylim(0,1.3); ax[1].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[1].set_ylabel(r"$T(k)=\sqrt{P_{\hat s}/P_{\rm true}}$")
ax[1].set_title("(b) transfer (amplitude)"); ax[1].grid(alpha=.3, which="both")
ax[2].fill_between(kc, R.mean(0)-R.std(0), R.mean(0)+R.std(0), color="C4", alpha=.2)
ax[2].semilogx(kc, R.mean(0), "C4-", lw=2); ax[2].axhline(1, ls="--", c="k", lw=1)
ax[2].set_ylim(0,1.05); ax[2].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[2].set_ylabel(r"$r(k)=P_\times/\sqrt{P_{\rm true}P_{\hat s}}$")
ax[2].set_title("(c) cross-correlation (phase)"); ax[2].grid(alpha=.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ic_pk.pdf"); plt.close(fig)
print("saved fig_ic_pk.pdf")

# ====================== (c) Gaussianity PDF ======================
xt = np.concatenate(pdf_t); xh = np.concatenate(pdf_h)
edges = np.linspace(-5, 5, 121); ctr = 0.5*(edges[1:]+edges[:-1])
ht,_ = np.histogram(xt, edges, density=True); hh,_ = np.histogram(xh, edges, density=True)
g = np.exp(-ctr**2/2)/np.sqrt(2*np.pi)
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.plot(ctr, g, "k--", lw=1.6, label="standard normal")
ax.plot(ctr, ht, "C0-", lw=2, label=r"true $\delta_{\rm lin}(s_{\rm true})$")
ax.plot(ctr, hh, "C3-", lw=2, label=r"recon $\delta_{\rm lin}(\hat{s})$")
ax.set_yscale("log"); ax.set_ylim(1e-5, 1)
ax.set_xlabel(r"$\delta_{\rm lin}/\sigma$"); ax.set_ylabel("PDF")
ax.set_title("IC one-point PDF: higher-order (3rd/4th) test")
txt = (f"true:  $S$={skt:+.3f},  $K$={ekt:+.3f}\n"
       f"recon: $S$={skh:+.3f},  $K$={ekh:+.3f}")
ax.text(0.025, 0.03, txt, transform=ax.transAxes, fontsize=10, va="bottom",
        family="monospace", bbox=dict(fc="white", ec="0.7", alpha=.9))
ax.legend(loc="upper right"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ic_gauss.pdf"); plt.close(fig)
print("saved fig_ic_gauss.pdf")

# ====================== (a) slabs (obj2) ======================
OBJ = 2; row = objs.index(OBJ)
def slab(flat):
    c = np.asarray(flat).reshape(N,N,N); z0=N//2-THICK//2
    return c[:,:,z0:z0+THICK].mean(2)
def od(flat):
    a = np.asarray(flat); return a/a.mean()-1.0
def dlin_slab(s):
    z0=N//2-THICK//2; return dlin(s)[:,:,z0:z0+THICK].mean(2)
s_hat=npz["s_mean"][row]; d_clean=npz["d_clean"][row]; d_mean=npz["d_mean"][row]
sl=dict(dobs=slab(od(d_obs_all[OBJ])), dmean=slab(od(d_mean)), dclean=slab(od(d_clean)),
        ichat=dlin_slab(s_hat), ictrue=dlin_slab(s_true_all[OBJ]))
sl["res"]=sl["dmean"]-sl["dclean"]
cv1=np.percentile(np.abs(np.concatenate([sl["dobs"].ravel(),sl["dclean"].ravel()])),99)
iv=np.percentile(np.abs(sl["ictrue"]),99); ext=[0,BOX,0,BOX]
fig,ax=plt.subplots(2,3,figsize=(14.5,9.6))
def sh(a,img,ti,vmax,sym=True):
    im=a.imshow(img.T,origin="lower",extent=ext,cmap="RdBu_r",vmin=(-vmax if sym else 0),vmax=vmax,aspect="equal")
    a.set_title(ti,fontsize=11); a.set_xlabel("Mpc"); a.set_ylabel("Mpc")
    fig.colorbar(im,ax=a,fraction=.046,pad=.04)
sh(ax[0,0],sl["dobs"], r"[1] input $d_{\rm obs}$ (observed today)",cv1)
sh(ax[0,1],sl["ichat"],r"[2] output IC $\delta_{\rm lin}(\hat{s})$",iv)
sh(ax[0,2],sl["dmean"],r"[3] re-evolved ${\rm PMWD}(\hat{s})$",cv1)
sh(ax[1,0],sl["dclean"],r"ref ${\rm PMWD}(s_{\rm true})$ (noiseless today)",cv1)
sh(ax[1,1],sl["ictrue"],r"ref true IC $\delta_{\rm lin}(s_{\rm true})$",iv)
sh(ax[1,2],sl["res"],   r"residual [3]$-$ref",cv1)
fig.suptitle(rf"$N=128$ obj{OBJ}: slab (thickness {THICK*4:.0f} Mpc)",fontsize=12)
fig.tight_layout(rect=[0,0,1,0.97]); fig.savefig(f"{OUT}/fig_ic_slabs.pdf"); plt.close(fig)
print("saved fig_ic_slabs.pdf")
