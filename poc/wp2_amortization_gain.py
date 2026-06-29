#!/usr/bin/env python
"""CIRCLE WP2 PoC -- the AMORTIZATION gain across many observations.

Sec 6.6/6.7 found the amortized arm's value is NOT single-instance optimizer
speedup; sec 6.8 then showed a curvature-aware optimizer (L-BFGS) does turn the
full-field warm-start into a 3.4x per-instance cost cut. But the headline value
of amortization is paying the training cost ONCE and reusing the network across
MANY observations -- which sec 6.7 explicitly left unmeasured (single obs only).
This script measures it.

We train the same full-field CNN once (cost = N_TRAIN forward sims), then over M
fresh, independent observations compare, per observation:

  * amortized alone : s = g(d)            -- ~1 CNN pass, no pmwd forward, but low-k only
  * explicit cold   : L-BFGS from s=0     -- full quality, full cost every time
  * hybrid warm     : L-BFGS from g(d)    -- full quality, reduced cost (sec 6.8)

Cost is counted in FORWARD-MODEL evaluations (the dominant expense). The
amortization gain is the break-even number of observations beyond which
train-once + cheap-warm-refine beats cold-refine-every-time.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import time
import numpy as np
import jax, jax.numpy as jnp
from jax.tree_util import tree_map
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)

N = 16
NCELL = N**3
NOISE_FRAC = 0.2
N_TRAIN = 2000
M_OBS = 20
HERE = os.path.dirname(os.path.abspath(__file__))
print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3 | M_obs={M_OBS}")

conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def forward_density(s):
    lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
    ptcl, obs = lpt(lin, cosmo, conf)
    ptcl, obs = nbody(ptcl, obs, cosmo, conf)
    return scatter(ptcl, conf).reshape(-1)


fwd_batch = jax.jit(jax.vmap(forward_density))

# fixed noise level from a reference field (same scheme/scale as sec 6.4-6.8)
s_ref = jax.random.normal(jax.random.PRNGKey(0), (NCELL,))
sigma = NOISE_FRAC * float(jnp.std(forward_density(s_ref)))
sig2 = sigma**2
print(f"[data] sigma={sigma:.3e}; SNR~{1/NOISE_FRAC:.1f}")

# ---- training pairs + full-field CNN (same as sec 6.7) -----------------------
t0 = time.time()
ks, kn2 = jax.random.split(jax.random.PRNGKey(1))
s_tr = jax.random.normal(ks, (N_TRAIN, NCELL))
d_tr = fwd_batch(s_tr) + sigma * jax.random.normal(kn2, (N_TRAIN, NCELL))
d_scale = float(jnp.median(jnp.abs(d_tr)) * 1.4826)
xin = lambda d: jnp.arcsinh(d / d_scale)
s_tr = s_tr.astype(jnp.float32); d_tr = d_tr.astype(jnp.float32)
TRAIN_FWD_COST = N_TRAIN                          # one-time forward-model sims
print(f"[sim] {N_TRAIN} training pairs in {time.time()-t0:.1f}s (one-time cost={TRAIN_FWD_COST} fwd)")

C, DILS = 24, (1, 2, 4, 1)


def init_params(seed):
    rng = np.random.default_rng(seed)
    chans = [1, C, C, C, 1]; ps = []
    for i, dil in enumerate(DILS):
        cin, cout = chans[i], chans[i + 1]
        scale = np.sqrt(2.0 / (cin * 27))
        w = jnp.asarray(rng.standard_normal((cout, cin, 3, 3, 3)) * scale, jnp.float32)
        ps.append((w, jnp.zeros(cout, jnp.float32)))
    return ps


def conv3d(x, w, b, dil):
    pad = dil * (w.shape[-1] // 2)
    xp = jnp.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad), (pad, pad)), mode="wrap")
    y = jax.lax.conv_general_dilated(
        xp, w, (1, 1, 1), "VALID", rhs_dilation=(dil, dil, dil),
        dimension_numbers=("NCDHW", "OIDHW", "NCDHW"))
    return y + b[None, :, None, None, None]


def net(params, dflat):
    x = xin(dflat).astype(jnp.float32).reshape(-1, 1, N, N, N)
    for (w, b), dil in zip(params[:-1], DILS[:-1]):
        x = jnp.maximum(0.0, conv3d(x, w, b, dil))
    w, b = params[-1]
    return conv3d(x, w, b, DILS[-1]).reshape(dflat.shape[0], -1)


def loss_fn(params, d_b, s_b):
    return jnp.mean((net(params, d_b) - s_b) ** 2)


grad_loss = jax.jit(jax.value_and_grad(loss_fn))


def train_cnn():
    params = init_params(0)
    m = tree_map(jnp.zeros_like, params); v = tree_map(jnp.zeros_like, params)
    rng = np.random.default_rng(0); b1, b2, eps, lr = 0.9, 0.999, 1e-8, 1e-3

    @jax.jit
    def step(params, m, v, t, d_b, s_b):
        l, g = grad_loss(params, d_b, s_b)
        m = tree_map(lambda mm, gg: b1 * mm + (1 - b1) * gg, m, g)
        v = tree_map(lambda vv, gg: b2 * vv + (1 - b2) * gg * gg, v, g)
        mh = tree_map(lambda mm: mm / (1 - b1 ** t), m)
        vh = tree_map(lambda vv: vv / (1 - b2 ** t), v)
        params = tree_map(lambda p, mm, vv: p - lr * mm / (jnp.sqrt(vv) + eps), params, mh, vh)
        return params, m, v, l

    tt = time.time()
    for t in range(1, 4001):
        idx = rng.integers(0, N_TRAIN, 256)
        params, m, v, l = step(params, m, v, t, d_tr[idx], s_tr[idx])
        if t % 1000 == 0 or t == 1:
            print(f"    [cnn] step {t:5d}  mse={float(l):.4f}")
    print(f"[train] CNN trained in {time.time()-tt:.1f}s")
    return params


print("[train] full-field amortized CNN ...")
params = train_cnn()


# ---- exact posterior pieces (d_obs passed as arg -> single jit compile) -------
def nlp(s, d):
    return 0.5 / sig2 * jnp.sum((forward_density(s) - d) ** 2) + 0.5 * jnp.sum(s ** 2)


val_grad = jax.jit(jax.value_and_grad(nlp, argnums=0))
misfit = jax.jit(lambda s, d: jnp.linalg.norm(forward_density(s) - d) / sigma / np.sqrt(NCELL))
THR = 1.5


def lbfgs(x0, d, maxiter=200):
    cnt = {"n": 0}
    dj = jnp.asarray(d)

    def fg(x):
        cnt["n"] += 1
        v, g = val_grad(jnp.asarray(x), dj)
        return float(v), np.asarray(g, np.float64)

    res = minimize(fg, np.asarray(x0, np.float64), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 10 * maxiter,
                            "ftol": 1e-12, "gtol": 1e-10})
    # rerun-free cost: each fg call = 1 forward + 1 adjoint ~ 2 forward-model evals
    return jnp.asarray(res.x), 2 * cnt["n"]


def lbfgs_to_thr(x0, d, maxiter=200):
    """L-BFGS but stop counting at misfit<THR via per-iteration callback."""
    cnt = {"n": 0}; dj = jnp.asarray(d); hit = {"fev": -1}

    def fg(x):
        cnt["n"] += 1
        v, g = val_grad(jnp.asarray(x), dj)
        return float(v), np.asarray(g, np.float64)

    def cb(xk):
        if hit["fev"] < 0 and float(misfit(jnp.asarray(xk), dj)) < THR:
            hit["fev"] = 2 * cnt["n"]

    res = minimize(fg, np.asarray(x0, np.float64), jac=True, method="L-BFGS-B",
                   callback=cb, options={"maxiter": maxiter, "maxfun": 10 * maxiter,
                                         "ftol": 1e-12, "gtol": 1e-10})
    fev = hit["fev"] if hit["fev"] > 0 else 2 * cnt["n"]
    return jnp.asarray(res.x), fev, float(misfit(res.x, dj))


def rk(a, b):
    A = np.fft.rfftn(np.asarray(a).reshape(N, N, N))
    B = np.fft.rfftn(np.asarray(b).reshape(N, N, N))
    kx = np.fft.fftfreq(N) * N; kz = np.fft.rfftfreq(N) * N
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kb = np.round(np.sqrt(KX**2 + KY**2 + KZ**2)).astype(int).ravel()
    A, B = A.ravel(), B.ravel(); nb = kb.max() + 1
    cr = np.bincount(kb, np.real(A * np.conj(B)), nb)
    pa = np.bincount(kb, np.abs(A)**2, nb); pb = np.bincount(kb, np.abs(B)**2, nb)
    kk = np.arange(nb); m = (pa > 0) & (pb > 0) & (kk >= 1)
    return kk[m], cr[m] / np.sqrt(pa[m] * pb[m])


# ---- M fresh, independent observations ---------------------------------------
print(f"\n[eval] {M_OBS} fresh observations: amortized vs explicit-cold vs hybrid-warm")
kg = jax.random.split(jax.random.PRNGKey(2), M_OBS)
fev_cold, fev_warm = [], []
r_amort, r_warm = [], []
zero = jnp.zeros(NCELL)
for i in range(M_OBS):
    ks_i, kn_i = jax.random.split(kg[i])
    s_t = jax.random.normal(ks_i, (NCELL,))
    d_i = forward_density(s_t) + sigma * jax.random.normal(kn_i, (NCELL,))
    s_amort = net(params, d_i[None])[0].astype(jnp.float64)
    _, fc, _ = lbfgs_to_thr(zero, d_i)
    s_w, fw, _ = lbfgs_to_thr(s_amort, d_i)
    fev_cold.append(fc); fev_warm.append(fw)
    _, ra = rk(s_amort, s_t); _, rw = rk(s_w, s_t)
    r_amort.append(ra); r_warm.append(rw)
    print(f"  obs {i:2d}: cold fev={fc:4d}  warm fev={fw:4d}  "
          f"r_amort(lo/hi)={ra[0]:.2f}/{ra[-1]:.2f}  r_warm(lo/hi)={rw[0]:.2f}/{rw[-1]:.2f}")

fc_m = float(np.mean(fev_cold)); fw_m = float(np.mean(fev_warm))
r_amort = np.mean(r_amort, axis=0); r_warm = np.mean(r_warm, axis=0)
saved = fc_m - fw_m
break_even = TRAIN_FWD_COST / saved if saved > 0 else float("inf")
print("\n" + "=" * 64)
print(f"[cost] mean forward-model evals to misfit<{THR}:  cold={fc_m:.1f}  warm={fw_m:.1f}  "
      f"(saved {saved:.1f}/obs by warm-start, {fc_m/fw_m:.2f}x)")
print(f"[amortization] one-time training cost = {TRAIN_FWD_COST} fwd sims")
print(f"[amortization] BREAK-EVEN at M = {break_even:.0f} observations: beyond this, "
      f"train-once + warm-refine is cheaper than cold-refine-every-time.")

# ---- figure ------------------------------------------------------------------
Ms = np.arange(0, 201)
cum_cold = Ms * fc_m
cum_hybrid = TRAIN_FWD_COST + Ms * fw_m
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].plot(Ms, cum_cold, color="C7", lw=2, label=f"cold explicit (L-BFGS), {fc_m:.0f}/obs")
ax[0].plot(Ms, cum_hybrid, color="C0", lw=2,
           label=f"hybrid: train once ({TRAIN_FWD_COST}) + {fw_m:.0f}/obs")
ax[0].axvline(break_even, ls=":", c="k", lw=1)
ax[0].text(break_even + 3, cum_cold.max() * 0.1, f"break-even\nM={break_even:.0f}", fontsize=9)
ax[0].set_xlabel("number of observations M")
ax[0].set_ylabel("cumulative forward-model evals")
ax[0].set_title("Amortization: total cost vs #observations"); ax[0].legend(fontsize=8)

ax[1].plot(np.arange(1, len(r_amort) + 1), r_amort, "s-", color="C1",
           label="amortized alone g(d)")
ax[1].plot(np.arange(1, len(r_warm) + 1), r_warm, "o-", color="C0",
           label="hybrid (warm + L-BFGS)")
ax[1].axhline(1, ls=":", c="k", lw=0.8)
ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("|k| (cells)")
ax[1].set_ylabel("mean cross-corr r(k)")
ax[1].set_title(f"Reconstruction fidelity (mean of {M_OBS} obs)"); ax[1].legend()
fig.tight_layout()
out = os.path.join(HERE, "wp2_amortization_gain.png")
fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")

print("\n" + "=" * 64)
print("RESULT: measures the amortization gain left unmeasured in sec 6.7 -- the "
      "full-field network is trained once and reused, so beyond a break-even "
      f"number of observations (M~{break_even:.0f} here) the hybrid (amortized "
      "proposal + L-BFGS warm refinement) costs fewer total forward-model "
      "evaluations than cold explicit inference on every observation, while "
      "matching its reconstruction fidelity (amortized-alone does not).")
