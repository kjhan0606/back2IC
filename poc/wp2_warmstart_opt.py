#!/usr/bin/env python
"""CIRCLE WP2 PoC -- does a CURVATURE-AWARE optimizer let the full-field
amortized warm-start actually pay off?

Both sec 6.6 (low-k NPE warm-start) and sec 6.7 (full-field CNN warm-start)
found essentially NO convergence speedup under Adam, and both flagged the same
caveat: "no speedup" is Adam-specific -- a curvature-aware optimizer
(Gauss-Newton / (L-)BFGS) might exploit a good initialization that first-order
Adam cannot. This script tests that caveat head-on.

Setup is identical to sec 6.4/6.7: same ground truth (PRNGKey(0)), same forward
F (verified WP1 adjoint), same analytic Gaussian prior score (-s). We obtain the
full-field warm start s_pred from the same hand-rolled 3D CNN as sec 6.7 (cached
to .npy), then refine the exact neg-log-posterior from cold (s=0) and warm
(s_pred) with THREE optimizers:

  * Adam            -- first-order reference (reproduces sec 6.7)
  * L-BFGS (scipy)  -- quasi-Newton, curvature from gradient history
  * Gauss-Newton/LM -- explicit GN Hessian H = J^T J / sigma^2 + I (full J at 16^3)

The fair cost metric is the number of FORWARD-MODEL evaluations (each forward, or
each adjoint = ~1 forward, or each jacrev = ~NCELL adjoints) to reach a target
data misfit. We report warm-vs-cold honestly for each optimizer.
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
HERE = os.path.dirname(os.path.abspath(__file__))
WARM_CACHE = os.path.join(HERE, "wp2_warm_spred.npy")
print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3")

conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def forward_density(s):
    lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
    ptcl, obs = lpt(lin, cosmo, conf)
    ptcl, obs = nbody(ptcl, obs, cosmo, conf)
    return scatter(ptcl, conf).reshape(-1)


fwd_batch = jax.jit(jax.vmap(forward_density))

# ---- ground-truth observation (same PRNGKey(0) as sec 6.4-6.7) ---------------
key = jax.random.PRNGKey(0)
k_s, k_n = jax.random.split(key)
s_true = jax.random.normal(k_s, (NCELL,))
d_clean = forward_density(s_true)
sigma = NOISE_FRAC * float(jnp.std(d_clean))
sig2 = sigma**2
d_obs = d_clean + sigma * jax.random.normal(k_n, (NCELL,))
print(f"[data] sigma={sigma:.3e}; SNR~{1/NOISE_FRAC:.1f}")


# ---- full-field amortized warm start (same CNN as sec 6.7) --------------------
def make_warm_start():
    if os.path.exists(WARM_CACHE):
        print(f"[warm] loading cached warm start {WARM_CACHE}")
        return jnp.asarray(np.load(WARM_CACHE))

    t0 = time.time()
    ks, kn2 = jax.random.split(jax.random.PRNGKey(1))
    s_tr = jax.random.normal(ks, (N_TRAIN, NCELL))
    d_tr = fwd_batch(s_tr) + sigma * jax.random.normal(kn2, (N_TRAIN, NCELL))
    d_scale = float(jnp.median(jnp.abs(d_tr)) * 1.4826)
    xin = lambda d: jnp.arcsinh(d / d_scale)
    s_tr = s_tr.astype(jnp.float32); d_tr = d_tr.astype(jnp.float32)
    print(f"[sim] {N_TRAIN} pairs in {time.time()-t0:.1f}s; d_scale={d_scale:.3f}")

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

    print("[warm] training full-field CNN ...")
    tt = time.time()
    for t in range(1, 4001):
        idx = rng.integers(0, N_TRAIN, 256)
        params, m, v, l = step(params, m, v, t, d_tr[idx], s_tr[idx])
        if t % 1000 == 0 or t == 1:
            print(f"    [cnn] step {t:5d}  mse={float(l):.4f}")
    print(f"[warm] CNN trained in {time.time()-tt:.1f}s")
    s_pred = net(params, d_obs[None])[0].astype(jnp.float64)
    np.save(WARM_CACHE, np.asarray(s_pred))
    return s_pred


s_pred = make_warm_start()


# ---- exact neg-log-posterior, gradient, misfit -------------------------------
def neg_log_post(s):
    d = forward_density(s)
    return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)


grad_nlp = jax.jit(jax.grad(neg_log_post))
val_grad = jax.jit(jax.value_and_grad(neg_log_post))
misfit = jax.jit(lambda s: jnp.linalg.norm(forward_density(s) - d_obs) / sigma / np.sqrt(NCELL))
jac_fn = jax.jit(jax.jacrev(forward_density))

THR = 1.5


def first_below(traj, thr=THR):
    hit = np.where(np.asarray(traj) < thr)[0]
    return int(hit[0]) if len(hit) else -1


# ---- (1) Adam (first-order reference) ----------------------------------------
def adam(x0, steps=400, lr=0.1):
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0); x = x0
    traj = [float(misfit(x))]; fev = [0]; nf = 0
    for t in range(1, steps + 1):
        g = grad_nlp(x); nf += 1                 # 1 adjoint ~ 1 forward
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        x = x - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8)
        traj.append(float(misfit(x))); fev.append(nf)
    return x, np.array(traj), np.array(fev)


# ---- (2) L-BFGS (scipy, quasi-Newton) ----------------------------------------
def lbfgs(x0, maxiter=200):
    cnt = {"n": 0}; traj = [float(misfit(x0))]; fev = [0]

    def fg(x):
        cnt["n"] += 1                            # 1 forward + 1 adjoint ~ 2 fwd
        v, g = val_grad(jnp.asarray(x))
        return float(v), np.asarray(g, np.float64)

    def cb(xk):
        traj.append(float(misfit(jnp.asarray(xk)))); fev.append(2 * cnt["n"])

    res = minimize(fg, np.asarray(x0, np.float64), jac=True, method="L-BFGS-B",
                   callback=cb, options={"maxiter": maxiter, "maxfun": 10 * maxiter,
                                         "ftol": 1e-12, "gtol": 1e-10})
    return jnp.asarray(res.x), np.array(traj), np.array(fev)


# ---- (3) Gauss-Newton / Levenberg-Marquardt (explicit GN Hessian) ------------
def gauss_newton(x0, iters=12, lam0=1e-2):
    x = x0; traj = [float(misfit(x))]; fev = [0]; nf = 0; lam = lam0
    I = jnp.eye(NCELL)
    for it in range(iters):
        r = forward_density(x) - d_obs; nf += 1
        J = jac_fn(x); nf += NCELL                # jacrev ~ NCELL adjoints
        g = J.T @ (r / sig2) + x
        H = (J.T @ J) / sig2 + I
        f0 = float(neg_log_post(x))
        for _ in range(8):                        # LM damping line search
            delta = jnp.linalg.solve(H + lam * jnp.diag(jnp.diag(H)), -g)
            xn = x + delta; nf += 1
            if float(neg_log_post(xn)) < f0:
                x = xn; lam = max(lam * 0.5, 1e-8); break
            lam = min(lam * 4.0, 1e6)
        traj.append(float(misfit(x))); fev.append(nf)
        if traj[-1] < 0.5:
            break
    return x, np.array(traj), np.array(fev)


cold = jnp.zeros(NCELL)
print("\n[run] Adam ...");        xa_c, ta_c, fa_c = adam(cold);      xa_w, ta_w, fa_w = adam(s_pred)
print("[run] L-BFGS ...");        xl_c, tl_c, fl_c = lbfgs(cold);     xl_w, tl_w, fl_w = lbfgs(s_pred)
print("[run] Gauss-Newton ...");  xg_c, tg_c, fg_c = gauss_newton(cold); xg_w, tg_w, fg_w = gauss_newton(s_pred)


def report(name, tc, fc, tw, fw):
    ic, iw = first_below(tc), first_below(tw)
    ec = int(fc[ic]) if ic >= 0 else -1
    ew = int(fw[iw]) if iw >= 0 else -1
    sp_iter = (ic / iw) if iw > 0 else float("nan")
    sp_fev = (ec / ew) if ew > 0 else float("nan")
    print(f"[{name}] to misfit<{THR}:  cold iter={ic} fev={ec}  |  warm iter={iw} fev={ew}  "
          f"|  speedup iter={sp_iter:.2f}x fev={sp_fev:.2f}x  "
          f"(init misfit cold={tc[0]:.2f} warm={tw[0]:.2f}, floor cold={tc.min():.2f} warm={tw.min():.2f})")
    return dict(ic=ic, iw=iw, ec=ec, ew=ew, sp_fev=sp_fev)


print("\n" + "=" * 64)
rA = report("Adam", ta_c, fa_c, ta_w, fa_w)
rL = report("L-BFGS", tl_c, fl_c, tl_w, fl_w)
rG = report("Gauss-Newton", tg_c, fg_c, tg_w, fg_w)

# ---- figure ------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for tc, tw, c, nm in [(ta_c, ta_w, "C3", "Adam"), (tl_c, tl_w, "C0", "L-BFGS"),
                      (tg_c, tg_w, "C2", "Gauss-Newton")]:
    ax[0].plot(tc, "--", color=c, lw=1.3, label=f"{nm} cold")
    ax[0].plot(tw, "-", color=c, lw=2.0, label=f"{nm} warm")
ax[0].axhline(THR, ls=":", c="k", lw=0.8)
ax[0].set_yscale("log"); ax[0].set_xlabel("optimizer iteration")
ax[0].set_ylabel("data misfit /sigma/sqrt(N)"); ax[0].set_xlim(0, 60)
ax[0].set_title("Convergence (warm solid vs cold dashed)"); ax[0].legend(fontsize=7, ncol=3)

labels = ["Adam", "L-BFGS", "Gauss-\nNewton"]
ec = [rA["ec"], rL["ec"], rG["ec"]]; ew = [rA["ew"], rL["ew"], rG["ew"]]
xpos = np.arange(3)
ax[1].bar(xpos - 0.2, ec, 0.4, color="C7", label="cold")
ax[1].bar(xpos + 0.2, ew, 0.4, color="C0", label="warm")
ax[1].set_yscale("log"); ax[1].set_xticks(xpos); ax[1].set_xticklabels(labels)
ax[1].set_ylabel(f"forward-model evals to misfit<{THR}")
ax[1].set_title("Cost to target: warm vs cold"); ax[1].legend()
fig.tight_layout()
out = os.path.join(HERE, "wp2_warmstart_opt.png")
fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")

print("\n" + "=" * 64)
print("RESULT: tests whether a curvature-aware optimizer (L-BFGS / Gauss-Newton) "
      "lets the full-field amortized warm-start reduce the cost of explicit "
      "refinement -- the open question flagged in sec 6.6/6.7 (where Adam showed "
      "no speedup). Numbers reported honestly above.")
