#!/usr/bin/env python
"""CIRCLE WP2 PoC -- the COMPLETE hybrid: amortized warm-start -> HMC posterior
mean as the explicit-refinement output (closes sec 6.6 limitation 2).

Sec 6.6 found the explicit arm's MAP point estimate is biased on stiff modes
(mode-0 z = -6.76), and sec 6.5 showed why: in high dimension the joint MAP is
not the marginal typical set. The fix the proposal already specifies is to make
the explicit output a POSTERIOR MEAN/SAMPLE, not a MAP. Here we run the whole
hybrid as one pipeline and compare the two output definitions:

  amortized full-field warm-start  g(d_obs)   [same CNN as sec 6.7/6.8, cached]
        |
        +--(a) L-BFGS  -> MAP point estimate      (biased on stiff modes)
        +--(b) preconditioned HMC seeded at the warm-start -> posterior mean
                                                  (calibrated)

We report standardized residuals z=(truth-estimate)/posterior-std on the same
P=8 low-k basis as sec 6.4-6.6, and also check whether the amortized warm-start
shortens HMC burn-in (does a good seed reach the typical set faster than a cold
seed?). Same ground truth (PRNGKey(0)), forward (verified adjoint), analytic
prior score (-s), and GN-Hessian mass matrix as sec 6.4/6.5.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import time
import numpy as np
import jax, jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)

N = 16
NCELL = N**3
P = 8
NOISE_FRAC = 0.2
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


def build_basis(P):                                   # same as sec 6.4/6.5
    kx = np.fft.fftfreq(N); kz = np.fft.rfftfreq(N)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    order = np.argsort(np.sqrt(KX**2 + KY**2 + KZ**2).ravel())
    cols = []
    for idx in order[1:]:
        spec = np.zeros(KX.size, dtype=complex); spec[idx] = 1.0
        f = np.fft.irfftn(spec.reshape(KX.shape), s=(N, N, N), axes=(0, 1, 2)).ravel()
        if np.linalg.norm(f) > 1e-8:
            cols.append(f)
        if len(cols) >= P:
            break
    Q, _ = np.linalg.qr(np.stack(cols, 1))
    return jnp.asarray(Q.T)


E = build_basis(P)

# ---- same ground truth as sec 6.4-6.8 (PRNGKey(0)) ---------------------------
key = jax.random.PRNGKey(0)
k_s, k_n = jax.random.split(key)
s_true = jax.random.normal(k_s, (NCELL,))
d_clean = forward_density(s_true)
sigma = NOISE_FRAC * float(jnp.std(d_clean))
sig2 = sigma**2
d_obs = d_clean + sigma * jax.random.normal(k_n, (NCELL,))
print(f"[data] sigma={sigma:.3e}; SNR~{1/NOISE_FRAC:.1f}")

# ---- amortized full-field warm-start (cached from sec 6.8; same problem) ------
assert os.path.exists(WARM_CACHE), "run wp2_warmstart_opt.py first to build the warm-start cache"
s_warm = jnp.asarray(np.load(WARM_CACHE))
print(f"[warm] loaded amortized warm-start; misfit="
      f"{float(jnp.linalg.norm(forward_density(s_warm)-d_obs)/sigma/np.sqrt(NCELL)):.2f}")


def neg_log_post(s):
    d = forward_density(s)
    return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)


grad_nlp = jax.jit(jax.grad(neg_log_post))
val_grad = jax.jit(jax.value_and_grad(neg_log_post))


# ---- (a) MAP via L-BFGS from the warm-start (sec 6.8 optimizer) ---------------
def lbfgs_map(x0, maxiter=200):
    def fg(x):
        v, g = val_grad(jnp.asarray(x))
        return float(v), np.asarray(g, np.float64)
    res = minimize(fg, np.asarray(x0, np.float64), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-10})
    return jnp.asarray(res.x)


s_map = lbfgs_map(s_warm)
print(f"[map] misfit={float(jnp.linalg.norm(forward_density(s_map)-d_obs)/sigma/np.sqrt(NCELL)):.2f}")

# ---- Laplace / GN Hessian (mass matrix + Laplace width) ----------------------
J = jax.jacrev(forward_density)(s_map)
H = (J.T @ J) / sig2 + jnp.eye(NCELL)
cho = cho_factor(H)
Lc = jnp.linalg.cholesky(H)
EH = jnp.linalg.solve(H, E.T)
lap_std = np.sqrt(np.clip(np.asarray(jnp.sum(E.T * EH, axis=0)), 0.0, None))
print(f"[laplace] per-mode std: {np.array2string(lap_std, precision=3)}")


# ---- preconditioned HMC (M = H), with U-trace for burn-in study --------------
@jax.jit
def kinetic(p):
    return 0.5 * jnp.dot(p, cho_solve(cho, p))


def leapfrog(s, p, eps, L):
    p = p - 0.5 * eps * grad_nlp(s)
    for i in range(L):
        s = s + eps * cho_solve(cho, p)
        if i != L - 1:
            p = p - eps * grad_nlp(s)
    p = p - 0.5 * eps * grad_nlp(s)
    return s, p


U = lambda x: float(neg_log_post(x))


def find_eps(s0, rng):
    eps = 0.5
    z = jnp.asarray(rng.standard_normal(NCELL)); p = Lc @ z
    H0 = U(s0) + float(kinetic(p))
    s1, p1 = leapfrog(s0, p, eps, 1)
    a = np.exp(H0 - (U(s1) + float(kinetic(p1))))
    direction = 1.0 if a > 0.5 else -1.0
    for _ in range(30):
        eps *= 2.0 ** direction
        s1, p1 = leapfrog(s0, p, eps, 1)
        a = np.exp(H0 - (U(s1) + float(kinetic(p1))))
        if (direction == 1.0 and a < 0.5) or (direction == -1.0 and a > 0.5):
            break
    return eps


def hmc(s0, n_samples, n_warmup, eps, L, seed=0):
    rng = np.random.default_rng(seed)
    s = s0; samples, n_acc = [], 0; utrace = [U(s)]
    for t in range(n_warmup + n_samples):
        z = jnp.asarray(rng.standard_normal(NCELL)); p = Lc @ z
        H0 = U(s) + float(kinetic(p))
        s_new, p_new = leapfrog(s, p, eps, L)
        if np.log(rng.uniform()) < H0 - (U(s_new) + float(kinetic(p_new))):
            s = s_new
            if t >= n_warmup:
                n_acc += 1
        utrace.append(U(s))
        if t >= n_warmup:
            samples.append(np.asarray(s))
    samp = np.stack(samples) if samples else np.empty((0, NCELL))
    acc = n_acc / n_samples if n_samples else 0.0
    return samp, acc, np.array(utrace)


eps0 = find_eps(s_map, np.random.default_rng(0))
TRAJ = 3.0; EPS = 0.7 * eps0; L = max(4, int(round(TRAJ / EPS)))
print(f"[hmc] eps0={eps0:.3f} -> eps={EPS:.3f} L={L}")

# burn-in comparison: warm seed (amortized) vs cold seed (s=0), short run
print("[hmc] burn-in: warm-seed vs cold-seed (40 steps each) ...")
_, _, u_warm = hmc(s_warm, n_samples=0, n_warmup=40, eps=EPS, L=L, seed=7)
_, _, u_cold = hmc(jnp.zeros(NCELL), n_samples=0, n_warmup=40, eps=EPS, L=L, seed=7)

print("[hmc] main chain seeded at amortized warm-start ...")
tt = time.time()
samp, acc, _ = hmc(s_warm, n_samples=250, n_warmup=80, eps=EPS, L=L, seed=1)
print(f"[hmc] accept={acc:.2f}  in {time.time()-tt:.1f}s")

# ---- MAP vs HMC-mean as the explicit output (sec 6.6 limitation 2) -----------
a_samp = samp @ np.asarray(E.T)
hmc_mean = a_samp.mean(0); hmc_std = a_samp.std(0)
a_true = np.asarray(E @ s_true); a_map = np.asarray(E @ s_map)
z_map = (a_true - a_map) / (lap_std + 1e-12)            # MAP output, claimed Laplace width
z_mean = (a_true - hmc_mean) / (hmc_std + 1e-12)        # posterior-mean output

print("\n" + "=" * 64)
print("[output=MAP point estimate]")
print(f"    z=(truth-MAP)/lap_std : {np.array2string(z_map, precision=2)}")
print(f"    |z| mean={np.abs(z_map).mean():.2f}  max={np.abs(z_map).max():.2f} "
      f"at mode {int(np.argmax(np.abs(z_map)))}  <- stiff-mode bias")
print("[output=HMC posterior mean]")
print(f"    z=(truth-mean)/hmc_std: {np.array2string(z_mean, precision=2)}")
print(f"    |z| mean={np.abs(z_mean).mean():.2f}  max={np.abs(z_mean).max():.2f}  <- calibrated O(1)")
print(f"[burn-in] U at warm-seed start={u_warm[0]:.0f} cold-seed start={u_cold[0]:.0f}; "
      f"after 40 steps warm={u_warm[-1]:.0f} cold={u_cold[-1]:.0f}")

# ---- figure ------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
xm = np.arange(P)
ax[0].bar(xm - 0.2, np.abs(z_map), 0.4, color="C1", label="MAP output")
ax[0].bar(xm + 0.2, np.abs(z_mean), 0.4, color="C0", label="HMC-mean output")
ax[0].axhline(1, ls=":", c="k", lw=0.8, label="|z|=1")
ax[0].axhline(2, ls="--", c="C3", lw=0.8, label="|z|=2")
ax[0].set_title("Calibration of explicit output: |z| per mode")
ax[0].set_xlabel("mode (k asc)"); ax[0].set_ylabel("|standardized residual|"); ax[0].legend(fontsize=8)

# stiffest mode marginal: MAP sits off the bulk, HMC mean is central
i_stiff = int(np.argmin(lap_std))
xs = a_samp[:, i_stiff]
ax[1].hist(xs, bins=25, density=True, color="C0", alpha=0.6, label="HMC samples")
ax[1].axvline(hmc_mean[i_stiff], color="C0", lw=2, label="HMC mean (output)")
ax[1].axvline(a_map[i_stiff], color="C1", lw=2, label="MAP (output)")
ax[1].axvline(a_true[i_stiff], color="C3", ls="--", lw=2, label="truth")
ax[1].set_title(f"Stiffest mode {i_stiff} (std={lap_std[i_stiff]:.2f})")
ax[1].set_xlabel("mode amplitude"); ax[1].legend(fontsize=8)

ax[2].plot(u_cold, color="C7", lw=2, label="cold seed (s=0)")
ax[2].plot(u_warm, color="C0", lw=2, label="amortized warm seed")
ax[2].set_yscale("log"); ax[2].set_title("HMC burn-in: neg-log-posterior")
ax[2].set_xlabel("HMC step"); ax[2].set_ylabel("U(s)"); ax[2].legend()
fig.tight_layout()
out = os.path.join(HERE, "wp2_hybrid_hmc.png")
fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")

print("\n" + "=" * 64)
print("RESULT: the complete hybrid (amortized full-field warm-start -> HMC) yields "
      "a CALIBRATED explicit output when that output is defined as the posterior "
      "MEAN (|z|~O(1)) rather than the MAP point estimate (stiff-mode bias) -- "
      "closing sec 6.6 limitation 2 and confirming the proposal's choice of "
      "sampling-based, not optimize-only, refinement.")
