#!/usr/bin/env python
"""Slab density figures for the PM forward-model grade (user request).

For a chosen test object show:
  [1] INPUT  : d_obs            -- observed current density (ML input)
  [2] OUTPUT : delta_lin(s_hat) -- reconstructed INITIAL condition density (ML output)
  [3] RE-EVOLVED : PMWD(s_hat)  -- current density re-grown from the reconstructed IC
Plus a truth-reference row for honest comparison:
  d_clean=PMWD(s_true), delta_lin(s_true), and the (d_mean-d_clean) residual.

IC "density" = linear_modes(s) (the white-noise param s itself is featureless).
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
from pmwd import linear_modes

N = 128
NCELL = N ** 3
BOX = N * 4.0                       # 512 Mpc
THICK = 16                          # slab thickness in cells (=64 Mpc)
OBJ = int(os.environ.get("OBJ", "2"))   # representative (mean r_clean ~0.50)

conf, cosmo, _, _ = build_world(N)

def slab(flat):
    c = np.asarray(flat).reshape(N, N, N)
    z0 = N // 2 - THICK // 2
    return c[:, :, z0:z0 + THICK].mean(axis=2)

def dlin_slab(s_flat):
    s = jnp.asarray(np.asarray(s_flat, np.float64).reshape(N, N, N))
    lin = np.asarray(linear_modes(s, cosmo, conf, real=True))   # real-space linear IC overdensity
    z0 = N // 2 - THICK // 2
    return lin[:, :, z0:z0 + THICK].mean(axis=2)

# --- load truth (input + true IC) and ML output ---
s_true_all, d_obs_all, sigma, _, _ = load_test("data128", NCELL)
npz = np.load("data128/wp2_pmscore_n128_e1.npz")
row = list(npz["obj_idx"]).index(OBJ)
s_hat = npz["s_mean"][row]          # ML output (white-noise param)
d_clean = npz["d_clean"][row]       # PMWD(s_true), noiseless current
d_mean = npz["d_mean"][row]         # PMWD(s_hat),  re-evolved current
metrics = {c: npz["rows"][row][i] for i, c in enumerate(npz["cols"])}

s_true = s_true_all[OBJ]
d_obs = d_obs_all[OBJ]

# overdensity delta = d/mean - 1 for current fields
def od(flat):
    a = np.asarray(flat); return a / a.mean() - 1.0

sl_dobs = slab(od(d_obs))
sl_dmean = slab(od(d_mean))
sl_dclean = slab(od(d_clean))
sl_ic_hat = dlin_slab(s_hat)
sl_ic_true = dlin_slab(s_true)
sl_res = sl_dmean - sl_dclean

# shared color scales
cur_v = np.percentile(np.abs(np.concatenate([sl_dobs.ravel(), sl_dclean.ravel()])), 99)
ic_v = np.percentile(np.abs(sl_ic_true), 99)

ext = [0, BOX, 0, BOX]
fig, ax = plt.subplots(2, 3, figsize=(15, 10.2))

def show(a, img, title, vmax, cmap, sym=True):
    vmin = -vmax if sym else 0
    im = a.imshow(img.T, origin="lower", extent=ext, cmap=cmap,
                  vmin=vmin, vmax=vmax, aspect="equal")
    a.set_title(title, fontsize=12)
    a.set_xlabel("Mpc"); a.set_ylabel("Mpc")
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)

# top row: the 3 requested images
show(ax[0, 0], sl_dobs, "[1] INPUT  d_obs\n(관측 현재밀도 δ, ML 입력)", cur_v, "RdBu_r")
show(ax[0, 1], sl_ic_hat, "[2] OUTPUT  δ_lin(s_hat)\n(재구성 초기조건, ML 출력)", ic_v, "RdBu_r")
show(ax[0, 2], sl_dmean, "[3] PMWD(s_hat)\n(초기조건→pmwd 재진화 현재밀도)", cur_v, "RdBu_r")
# bottom row: truth references + residual
show(ax[1, 0], sl_dclean, "(참조) PMWD(s_true)=d_clean\n(참 현재밀도, 무잡음)", cur_v, "RdBu_r")
show(ax[1, 1], sl_ic_true, "(참조) δ_lin(s_true)\n(참 초기조건)", ic_v, "RdBu_r")
show(ax[1, 2], sl_res, "(잔차) [3]−d_clean\n(재진화 − 참 현재)", cur_v, "RdBu_r")

ttl = (f"N=128  obj{OBJ}  (e1 single member)   slab thickness {THICK*4:.0f} Mpc\n"
       f"χ²/dof={metrics['chi2_mean']:.1f}× floor   "
       f"global pixel r(D1,D2)={metrics['r_clean']:.2f}   "
       f"r(k) lo/mid/hi={metrics['rk_lo']:.2f}/{metrics['rk_mid']:.2f}/{metrics['rk_hi']:.2f}   "
       f"r_IC(s)={metrics['r_IC']:.2f}")
fig.suptitle(ttl, fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = f"data128/wp2_pm_slabs_obj{OBJ}.png"
fig.savefig(out, dpi=120)
print("metrics row:", {k: round(float(v), 3) for k, v in metrics.items()})
print("saved", out)
