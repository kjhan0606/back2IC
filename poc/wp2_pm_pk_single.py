#!/usr/bin/env python
"""Single log-log panel: IC power spectrum P(k), true vs reconstructed."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ("NotoSansCJKkr-Regular.otf", "NotoSansCJKkr-Bold.otf"):
    _p = os.path.expanduser(f"~/.fonts/{_f}")
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False

from wp2_hybrid_scalable import build_world, load_test
from pmwd import linear_modes, linear_power, growth

N = 128; NCELL = N ** 3; BOX = N * 4.0
conf, cosmo, _, _ = build_world(N)
dx = BOX / N
kx = 2 * np.pi * np.fft.fftfreq(N, d=dx); kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
kk = np.sqrt(KX**2 + KY**2 + KZ**2)
kf = 2*np.pi/BOX; kny = np.pi/dx
bins = np.arange(0.5*kf, kny, kf); m = kk > 0
idx = np.digitize(kk[m], bins); V = BOX**3; cv = dx**3

def pk(d):
    f = np.fft.rfftn(d)*cv; P = (np.abs(f)**2)/V
    kc, p = [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() < 1: continue
        kc.append(kk[m][sel].mean()); p.append(P[m][sel].mean())
    return np.array(kc), np.array(p)

def dlin(s):
    return np.asarray(linear_modes(jnp.asarray(np.asarray(s, np.float64).reshape(N,N,N)),
                                   cosmo, conf, real=True))

s_true_all, _, _, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz"); objs = list(npz["obj_idx"])
Pt, Ph = [], []
for o in objs:
    r = objs.index(o)
    kc, pt = pk(dlin(s_true_all[o])); _, ph = pk(dlin(npz["s_mean"][r]))
    Pt.append(pt); Ph.append(ph)
Pt = np.array(Pt); Ph = np.array(Ph)
# linear_modes uses a=None (growth-UNSCALED template); overlay the SAME convention.
# (linear_power(k,None) == linear_power(k,1)/D_pmwd(1)^2; pmwd growth is normalized D->a, not D(1)=1)
Plin = np.asarray(linear_power(jnp.asarray(kc), None, cosmo, conf))

fig, ax = plt.subplots(figsize=(8.5, 6.5))
ax.fill_between(kc, Pt.mean(0)-Pt.std(0), Pt.mean(0)+Pt.std(0), color="C0", alpha=0.2)
ax.plot(kc, Pt.mean(0), "C0-", lw=2.2, label="참 초기조건  δ_lin(s_true)")
ax.fill_between(kc, Ph.mean(0)-Ph.std(0), Ph.mean(0)+Ph.std(0), color="C3", alpha=0.2)
ax.plot(kc, Ph.mean(0), "C3-", lw=2.2, label="재구성 초기조건  δ_lin(s_hat)")
ax.plot(kc, Plin, "k--", lw=1.6, label="linear_power(k, a=None)  (성장 미적용 템플릿 = linear_modes 입력)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("log k   [k in 1/Mpc]", fontsize=12)
ax.set_ylabel("log P(k)   [P in Mpc³]", fontsize=12)
ax.set_title("N=128 초기조건 파워스펙트럼  (12객체 평균±1σ, e1)", fontsize=13)
ax.legend(fontsize=11); ax.grid(alpha=0.3, which="both")
fig.tight_layout()
out = "data128/wp2_pm_ic_pk_loglog.png"
fig.savefig(out, dpi=130)
print("saved", out)
