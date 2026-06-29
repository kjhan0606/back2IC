#!/usr/bin/env python
"""Initial-condition power spectrum: true vs reconstructed (ML output).

IC density = delta_lin = linear_modes(s, real=True).
For each of the 12 test objects compute P_true(k), P_hat(k), cross r(k),
transfer T(k)=sqrt(P_hat/P_true). Average over objects; honest report.
"""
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

from wp2_hybrid_scalable import build_world, load_test   # enables x64
from pmwd import linear_modes, linear_power

N = 128
NCELL = N ** 3
BOX = N * 4.0                       # 512 Mpc
conf, cosmo, _, _ = build_world(N)

# ---- binning grid (shared) ----
dx = BOX / N
kx = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
kk = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
kf = 2 * np.pi / BOX
kny = np.pi / dx
bins = np.arange(0.5 * kf, kny, kf)
m = kk > 0
idx = np.digitize(kk[m], bins)
V = BOX ** 3
cv = dx ** 3

def fields_pk(d1, d2):
    """auto P1,P2,P_true normalization + cross; binned. d are real cubes (mean~0)."""
    f1 = np.fft.rfftn(d1) * cv
    f2 = np.fft.rfftn(d2) * cv
    P1 = (np.abs(f1) ** 2) / V
    P2 = (np.abs(f2) ** 2) / V
    Px = (f1 * np.conj(f2)).real / V
    kc, p1, p2, px = [], [], [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() < 1:
            continue
        kc.append(kk[m][sel].mean())
        p1.append(P1[m][sel].mean())
        p2.append(P2[m][sel].mean())
        px.append(Px[m][sel].mean())
    return (np.array(kc), np.array(p1), np.array(p2), np.array(px))

def dlin(s_flat):
    s = jnp.asarray(np.asarray(s_flat, np.float64).reshape(N, N, N))
    return np.asarray(linear_modes(s, cosmo, conf, real=True))

# ---- data ----
s_true_all, _, _, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz")
objs = list(npz["obj_idx"])

P_true, P_hat, R, T = [], [], [], []
for o in objs:
    row = objs.index(o)
    dt = dlin(s_true_all[o])
    dh = dlin(npz["s_mean"][row])
    kc, pt, ph, px = fields_pk(dt, dh)
    P_true.append(pt); P_hat.append(ph)
    R.append(px / np.sqrt(pt * ph))
    T.append(np.sqrt(ph / pt))
P_true = np.array(P_true); P_hat = np.array(P_hat)
R = np.array(R); T = np.array(T)
Pt_m, Pt_s = P_true.mean(0), P_true.std(0)
Ph_m, Ph_s = P_hat.mean(0), P_hat.std(0)
R_m, R_s = R.mean(0), R.std(0)
T_m, T_s = T.mean(0), T.std(0)

# linear theory reference (a=1)
Plin = np.asarray(linear_power(jnp.asarray(kc), 1.0, cosmo, conf))

# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
ax[0].loglog(kc, Plin, "k--", lw=1.5, label="선형이론 P(k) a=1")
ax[0].fill_between(kc, Pt_m - Pt_s, Pt_m + Pt_s, color="C0", alpha=0.2)
ax[0].loglog(kc, Pt_m, "C0-", lw=2, label="참 초기조건  δ_lin(s_true)")
ax[0].fill_between(kc, Ph_m - Ph_s, Ph_m + Ph_s, color="C3", alpha=0.2)
ax[0].loglog(kc, Ph_m, "C3-", lw=2, label="재구성 초기조건  δ_lin(s_hat)")
ax[0].set_xlabel("k [1/Mpc]"); ax[0].set_ylabel("P(k) [Mpc³]")
ax[0].set_title("(1) 초기조건 파워스펙트럼  (12객체 평균±1σ)")
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3, which="both")

ax[1].fill_between(kc, T_m - T_s, T_m + T_s, color="C2", alpha=0.2)
ax[1].semilogx(kc, T_m, "C2-", lw=2)
ax[1].axhline(1.0, ls="--", c="k", lw=1)
ax[1].set_ylim(0, 1.3); ax[1].set_xlabel("k [1/Mpc]")
ax[1].set_ylabel("T(k) = √(P_hat / P_true)")
ax[1].set_title("(2) transfer (진폭 복원율)")
ax[1].grid(alpha=0.3, which="both")

ax[2].fill_between(kc, R_m - R_s, R_m + R_s, color="C4", alpha=0.2)
ax[2].semilogx(kc, R_m, "C4-", lw=2)
ax[2].axhline(1.0, ls="--", c="k", lw=1)
ax[2].axhline(0.5, ls=":", c="C3", lw=1)
ax[2].set_ylim(0, 1.05); ax[2].set_xlabel("k [1/Mpc]")
ax[2].set_ylabel("r(k) = P_x / √(P_true·P_hat)")
ax[2].set_title("(3) cross-correlation (위상 복원율)")
ax[2].grid(alpha=0.3, which="both")

fig.suptitle("N=128  초기조건 P(k): 참값 vs 재구성(e1 single member)  box=512 Mpc", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = "data128/wp2_pm_ic_pk.png"
fig.savefig(out, dpi=120)

# honest text summary
def band(lo, hi):
    sel = (kc >= lo) & (kc < hi)
    return T_m[sel].mean(), R_m[sel].mean()
print(f"k_f={kf:.4f}  k_ny={kny:.3f} /Mpc  nbins={len(kc)}")
for name, lo, hi in [("low  k<0.05", 0, 0.05), ("k 0.05-0.1", 0.05, 0.1),
                     ("mid  0.1-0.3", 0.1, 0.3), ("high k>0.3", 0.3, kny)]:
    t, r = band(lo, hi)
    print(f"  {name:14s}: T={t:.3f}  r={r:.3f}")
print("saved", out)
