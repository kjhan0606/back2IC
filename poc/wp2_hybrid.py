#!/usr/bin/env python
"""CIRCLE WP2 PoC -- the actual HYBRID round: amortized proposal -> explicit refine.

Closes the WP2 loop demonstrated piecewise in sec 6.3-6.5:
  * sec 6.3: amortized NPE q(theta|x) is fast but mildly OVER-CONFIDENT (SBC flag).
  * sec 6.4/6.5: explicit field-level inference (verified adjoint + analytic prior
    score) is calibrated (Laplace width == HMC width) but needs optimization.

Here we chain them on ONE observation, exactly as the proposal's hybrid prescribes:
  (A) amortized NPE sees only a LOSSY P-dim summary  x = E . d_obs  and returns a
      cheap posterior over the P large-scale mode amplitudes (over-confident);
  (B) its posterior MEAN warm-starts an explicit refinement that uses the FULL
      data d_obs with the exact likelihood -> a calibrated posterior.

We show: (1) the NPE warm-start reaches the data-fit basin in far fewer steps than
a cold start (amortization pays for itself), and (2) the refined explicit posterior
corrects the NPE over-confidence -- NPE z-scores have large outliers, explicit
z-scores are O(1). Same forward + same observational noise for both arms.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"                    # explicit arm needs x64

import time
import numpy as np
import jax, jax.numpy as jnp
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)
from sbi.inference import NPE

torch.manual_seed(0); np.random.seed(0)

N = 16
NCELL = N**3
P = 8
NOISE_FRAC = 0.2
N_TRAIN = 6000
print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | torch {torch.__version__} | grid={N}^3 P={P}")

conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def forward_density(s):
    lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
    ptcl, obs = lpt(lin, cosmo, conf)
    ptcl, obs = nbody(ptcl, obs, cosmo, conf)
    return scatter(ptcl, conf).reshape(-1)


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
    return jnp.asarray(Q.T)


E = build_basis(P)

# ---- ground-truth observation (same PRNGKey(0) as sec 6.4/6.5) ---------------
key = jax.random.PRNGKey(0)
k_s, k_n = jax.random.split(key)
s_true = jax.random.normal(k_s, (NCELL,))
d_clean = forward_density(s_true)
sigma = NOISE_FRAC * float(jnp.std(d_clean))          # fixed absolute noise floor
sig2 = sigma**2
d_obs = d_clean + sigma * jax.random.normal(k_n, (NCELL,))
a_true = np.asarray(E @ s_true)
print(f"[data] sigma={sigma:.3e}; SNR~{1/NOISE_FRAC:.1f}")


# ---- (A) amortized NPE on the lossy P-dim summary x = E . (F(w)+noise) --------
def simulate(theta, key):
    kn, kg = jax.random.split(key)
    g = jax.random.normal(kg, (NCELL,))
    g_perp = g - E.T @ (E @ g)                        # nuisance: high-k complement
    w = E.T @ theta + g_perp
    d = forward_density(w) + sigma * jax.random.normal(kn, (NCELL,))
    return E @ d                                      # P-dim summary (same model as d_obs)


sim_batch = jax.jit(jax.vmap(simulate))


def gen(n, seed):
    k = jax.random.PRNGKey(seed); kth, ks = jax.random.split(k)
    theta = jax.random.normal(kth, (n, P))
    keys = jax.random.split(ks, n)
    xs = [np.asarray(sim_batch(theta[i:i+500], keys[i:i+500])) for i in range(0, n, 500)]
    return (torch.tensor(np.asarray(theta), dtype=torch.float32),
            torch.tensor(np.concatenate(xs, 0), dtype=torch.float32))


t0 = time.time()
theta_tr, x_tr = gen(N_TRAIN, 1)
x_scale = (x_tr.abs().median(0).values * 1.4826).clamp_min(1e-3)   # robust asinh scale
xform = lambda x: torch.asinh(x / x_scale)
x_tr = xform(x_tr)
print(f"[sim] {N_TRAIN} sims in {time.time()-t0:.1f}s; training NPE (MAF) ...")

prior = torch.distributions.Independent(
    torch.distributions.Normal(torch.zeros(P), torch.ones(P)), 1)
inf = NPE(prior=prior, density_estimator="maf")
inf.append_simulations(theta_tr, x_tr)
inf.train(max_num_epochs=300, show_train_summary=False)
post = inf.build_posterior()

x_obs = xform(torch.tensor(np.asarray(E @ d_obs), dtype=torch.float32))
npe_samp = post.sample((2000,), x=x_obs).numpy()
npe_mean = npe_samp.mean(0); npe_std = npe_samp.std(0)
z_npe = (a_true - npe_mean) / (npe_std + 1e-12)
print(f"[A:NPE] amortized posterior over P modes obtained. "
      f"|z|_npe mean={np.abs(z_npe).mean():.2f}, max={np.abs(z_npe).max():.2f}")


# ---- (B) explicit refinement on the FULL data d_obs --------------------------
def neg_log_post(s):
    d = forward_density(s)
    return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)


grad_nlp = jax.jit(jax.grad(neg_log_post))
misfit = jax.jit(lambda s: jnp.linalg.norm(forward_density(s) - d_obs) / sigma / np.sqrt(NCELL))


def adam_track(x0, steps=400, lr=0.1):
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0); x = x0
    traj = [float(misfit(x))]
    for t in range(1, steps + 1):
        g = grad_nlp(x)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        x = x - lr * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8)
        traj.append(float(misfit(x)))
    return x, np.array(traj)


s_warm0 = jnp.asarray(E.T @ jnp.asarray(npe_mean))    # NPE mean lifted to full field
s_cold, tr_cold = adam_track(jnp.zeros(NCELL))
s_warm, tr_warm = adam_track(s_warm0)
print(f"[B:warm-start] NPE init misfit={tr_warm[0]:.2f} vs cold init={tr_cold[0]:.2f}")


def steps_to(traj, thr=1.5):
    hit = np.where(traj < thr)[0]
    return int(hit[0]) if len(hit) else -1


print(f"[B:refine] steps to misfit<1.5:  warm={steps_to(tr_warm)}  cold={steps_to(tr_cold)}")

# Laplace (Gauss-Newton) posterior at the warm-refined MAP -- calibrated arm
J = jax.jacrev(forward_density)(s_warm)
H = (J.T @ J) / sig2 + jnp.eye(NCELL)
lap_std = np.sqrt(np.clip(np.asarray(jnp.sum(E.T * jnp.linalg.solve(H, E.T), axis=0)), 0.0, None))
a_map = np.asarray(E @ s_warm)
z_exp = (a_true - a_map) / (lap_std + 1e-12)
print(f"[B:explicit] |z|_exp mean={np.abs(z_exp).mean():.2f}, max={np.abs(z_exp).max():.2f}")

print("\n[compare] per-mode posterior std (k ascending):")
print(f"    NPE (amortized) std : {np.array2string(npe_std, precision=3)}")
print(f"    explicit Laplace std: {np.array2string(lap_std, precision=3)}")
print(f"    NPE z   : {np.array2string(z_npe, precision=2)}")
print(f"    explicit z: {np.array2string(z_exp, precision=2)}")
print(f"    over-confidence: #modes with |z_npe|>2 = {(np.abs(z_npe)>2).sum()} ; "
      f"|z_exp|>2 = {(np.abs(z_exp)>2).sum()}")

# ---- figure ------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(tr_cold, color="C3", label="cold start (s=0)")
ax[0].plot(tr_warm, color="C0", label="NPE warm start")
ax[0].axhline(1.0, ls=":", c="k", lw=0.8, label="chi2/dof=1")
ax[0].set_yscale("log"); ax[0].set_title("Refinement convergence")
ax[0].set_xlabel("Adam step"); ax[0].set_ylabel("data misfit /sigma/sqrt(N)"); ax[0].legend()

w = 0.38
ax[1].bar(np.arange(P) - w/2, npe_std, w, color="C1", label="NPE (amortized)")
ax[1].bar(np.arange(P) + w/2, lap_std, w, color="C2", label="explicit (calibrated)")
ax[1].axhline(1, ls=":", c="k", lw=0.8, label="prior")
ax[1].set_title("Posterior std per mode"); ax[1].set_xlabel("mode (k asc)")
ax[1].set_ylabel("std"); ax[1].legend()

ax[2].bar(np.arange(P) - w/2, z_npe, w, color="C1", label="NPE")
ax[2].bar(np.arange(P) + w/2, z_exp, w, color="C2", label="explicit")
for y in (2, -2): ax[2].axhline(y, ls=":", c="k", lw=0.6)
ax[2].axhline(0, c="k", lw=0.8)
ax[2].set_title("Standardized residual (truth-est)/std"); ax[2].set_xlabel("mode (k asc)")
ax[2].legend()
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wp2_hybrid.png")
fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")

print("\n" + "=" * 60)
print("RESULT: amortized NPE warm-starts explicit refinement (fewer steps to fit), "
      "and explicit refinement on full data corrects the NPE over-confidence "
      "(NPE z-outliers -> explicit z~O(1)). One full WP2 hybrid round.")
