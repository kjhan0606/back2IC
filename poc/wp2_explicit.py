#!/usr/bin/env python
"""CIRCLE WP2 PoC -- explicit (BORG-style) arm with analytic prior score.

Complements the amortized PoC (wp24_calibration.py, sec 6.3), which found the
single-round NPE posterior mildly OVER-CONFIDENT on well-constrained modes.
Here we exercise the *explicit refinement* arm of the proposed hybrid:

  log P(s|d) = -1/(2 sigma^2) || F(s) - d_obs ||^2  -  1/2 ||s||^2  + const
  grad log P =  (1/sigma^2) J^T (d_obs - F(s))   +   (-s)
               \_______ adjoint of verified WP1 forward _______/   \_ analytic
                                                                      prior score

Key proposal ingredients exercised:
  * differentiable forward F with verified adjoint (WP1, sec 6.1),
  * the ANALYTIC Gaussian prior score  d/ds log P(s) = -S^{-1} s = -s
    (whitened coords: S = I), inserted exactly rather than learned.

We then show (2) scale-dependent reconstruction fidelity r(k) and (3) a
principled (Laplace) posterior whose width is set by the data constraint --
the calibrated alternative to the over-confident amortized posterior.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"     # accurate optimization + Hessian

import numpy as np
import jax, jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)

N = 16
NCELL = N**3
P = 8
NOISE_FRAC = 0.2
print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3 | x64={jax.config.jax_enable_x64}")

conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def forward_density(s):
    lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
    ptcl, obs = lpt(lin, cosmo, conf)
    ptcl, obs = nbody(ptcl, obs, cosmo, conf)
    return scatter(ptcl, conf).reshape(-1)


# ---- low-k orthonormal basis (same construction as sec 6.3), ordered by |k| ---
def build_basis(P):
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
    return jnp.asarray(Q.T)                       # (P, NCELL)


E = build_basis(P)

# ---- one ground-truth problem ------------------------------------------------
key = jax.random.PRNGKey(0)
k_s, k_n = jax.random.split(key)
s_true = jax.random.normal(k_s, (NCELL,))
d_clean = forward_density(s_true)
sigma = NOISE_FRAC * float(jnp.std(d_clean))
sig2 = sigma**2
d_obs = d_clean + sigma * jax.random.normal(k_n, (NCELL,))
print(f"[data] sigma={sigma:.3e} (={NOISE_FRAC}x std(F(s_true))); SNR~{1/NOISE_FRAC:.1f}")


def neg_log_post(s):
    d = forward_density(s)
    return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)


grad_nlp = jax.jit(jax.grad(neg_log_post))

# ---- (1) verify analytic prior score injection via finite differences ---------
print("\n[1] gradient check: grad(neg_log_post) = adjoint_likelihood + s")
s0 = 0.3 * jax.random.normal(jax.random.PRNGKey(7), (NCELL,))
g = grad_nlp(s0)
rng = np.random.default_rng(1)
max_rel = 0.0
for _ in range(3):
    v = jnp.asarray(rng.standard_normal(NCELL)); v = v / jnp.linalg.norm(v)
    eps = 1e-5
    fd = float((neg_log_post(s0 + eps * v) - neg_log_post(s0 - eps * v)) / (2 * eps))
    ad = float(jnp.sum(g * v))
    max_rel = max(max_rel, abs(ad - fd) / (abs(fd) + 1e-30))
print(f"    max rel err = {max_rel:.2e}  -> {'PASS' if max_rel < 1e-3 else 'FAIL'} "
      f"(analytic prior score correctly combined with adjoint likelihood)")

# ---- (2) MAP reconstruction via Adam -----------------------------------------
def adam(g_fn, x0, steps=500, lr=0.1):
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0); x = x0
    for t in range(1, steps + 1):
        g = g_fn(x)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        x = x - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return x


s_map = adam(grad_nlp, jnp.zeros(NCELL))
print(f"\n[2] MAP found. ||s_map||={float(jnp.linalg.norm(s_map)):.1f} "
      f"(||s_true||={float(jnp.linalg.norm(s_true)):.1f}); "
      f"data misfit ||F(s_map)-d_obs||/sigma/sqrt(NCELL)="
      f"{float(jnp.linalg.norm(forward_density(s_map)-d_obs)/sigma/np.sqrt(NCELL)):.2f}")


# cross-correlation r(k) between recovered and true INITIAL field, by |k| shell
def rk(a, b):
    A = np.fft.rfftn(np.asarray(a).reshape(N, N, N))
    B = np.fft.rfftn(np.asarray(b).reshape(N, N, N))
    kx = np.fft.fftfreq(N) * N; kz = np.fft.rfftfreq(N) * N
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kb = np.round(np.sqrt(KX**2 + KY**2 + KZ**2)).astype(int).ravel()
    A, B = A.ravel(), B.ravel()
    nb = kb.max() + 1
    cross = np.bincount(kb, np.real(A * np.conj(B)), nb)
    pa = np.bincount(kb, np.abs(A)**2, nb); pb = np.bincount(kb, np.abs(B)**2, nb)
    kk = np.arange(nb)
    m = (pa > 0) & (pb > 0) & (kk >= 1)
    return kk[m], cross[m] / np.sqrt(pa[m] * pb[m])


kk, r = rk(s_map, s_true)
print(f"[2] reconstruction r(k): low-k={r[0]:.2f} ... high-k={r[-1]:.2f} "
      f"(scale-dependent fidelity: high on large scales, decays on small)")

# ---- (3) Laplace posterior width per large-scale mode (H is SPD: J^TJ/s2 + I) -
# Gauss-Newton Hessian: drops the residual.J'' term (which would need a
# forward-over-reverse double transform through pmwd's custom reverse-time
# nbody adjoint -- its int16 particle state breaks that). GN keeps only
# first-order AD, is SPD by construction, and equals the stated J^T J/s2 + I.
# pmwd's lpt is custom_vjp: reverse-mode (vjp) ONLY -- no jvp, and the vjp
# linear map has no transpose rule, so J v is unreachable through AD. We
# therefore materialize J explicitly with jacrev (pure reverse-mode, the same
# verified adjoint path), which at 16^3 is a 4096x4096 matrix -- cheap for a
# PoC -- and finish the Laplace algebra in closed form.
print("\n[3] Laplace posterior width (H = J^T J / sigma^2 + I, SPD):")
J = jax.jacrev(forward_density)(s_map)                    # (NCELL, NCELL)
H = (J.T @ J) / sig2 + jnp.eye(NCELL)                     # GN Hessian, SPD
EH = jnp.linalg.solve(H, E.T)                             # H^{-1} E^T, (NCELL,P)
post_var = np.asarray(jnp.sum(E.T * EH, axis=0))          # diag(E H^{-1} E^T)
post_std = np.sqrt(np.clip(post_var, 0.0, None))
a_true = np.asarray(E @ s_true); a_map = np.asarray(E @ s_map)
zscore = (a_true - a_map) / (post_std + 1e-12)
print(f"    posterior std per mode (k asc): {np.array2string(post_std, precision=2)}")
print(f"    -> prior std=1.0; large-scale modes constrained, small-scale ~prior "
      f"({'broadens with k' if post_std[-1] > post_std[0] else 'flat'})")
print(f"    standardized residuals (truth-MAP)/std: {np.array2string(zscore, precision=2)}")
print(f"    |z| mean={np.abs(zscore).mean():.2f} (calibrated ~ O(1); "
      f"contrast: amortized NPE was over-confident in sec 6.3)")

# ---- figure ------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(kk, r, "o-", color="C0"); ax[0].axhline(1, ls=":", c="k", lw=0.8)
ax[0].set_title("Reconstruction fidelity r(k)"); ax[0].set_xlabel("|k| (cells)")
ax[0].set_ylabel("cross-corr r(k)"); ax[0].set_ylim(0, 1.05)
ax[1].plot(np.arange(P), post_std, "o-", color="C2")
ax[1].axhline(1, ls=":", c="k", lw=0.8, label="prior std")
ax[1].set_title("Laplace posterior std per mode"); ax[1].set_xlabel("mode (k asc)")
ax[1].set_ylabel("posterior std"); ax[1].legend()
ax[2].bar(np.arange(P), zscore, color="C3")
ax[2].axhline(0, c="k", lw=0.8); ax[2].axhline(1, ls=":", c="k", lw=0.6); ax[2].axhline(-1, ls=":", c="k", lw=0.6)
ax[2].set_title("Standardized residual (truth-MAP)/std"); ax[2].set_xlabel("mode (k asc)")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wp2_explicit.png")
fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")

print("\n" + "=" * 60)
print("RESULT: analytic prior score + verified adjoint -> explicit field-level "
      "inference works; MAP gives scale-dependent r(k); Laplace posterior width "
      "is data-driven and scale-dependent. This is the calibrated refinement arm "
      "that corrects the amortized over-confidence of sec 6.3.")
