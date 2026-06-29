#!/usr/bin/env python
"""CIRCLE WP2 -- training-free Diffusion Posterior Sampling (DPS) for the IC field.

WHY (verdicts so far): low-k posterior over-confidence at N=128 is sampling/geometry-
limited. Gradient MCMC fails: fixed-L HMC blows up (obj2 low-k std(z)=32.7) and NUTS is
no better (even at max tree depth 10 it pins at 1023 leapfrog, ESS~20/100, control worse
than HMC, obj2 worse=62). The posterior geometry is pathological for Hamiltonian
trajectories. We test whether a diffusion sampler escapes it.

KEY STRUCTURE we exploit: in CIRCLE the IC field s is, by construction, white noise
s ~ N(0, I). So:
  * the PRIOR score is exact and analytic: grad log p(s) = -s  (no network to train),
  * under a VP-SDE the noised prior marginal stays N(0,I): grad log p_t(s_t) = -s_t,
  * we already have a DIFFERENTIABLE forward g = pmwd PM solver for the likelihood.
=> a TRAINING-FREE diffusion posterior sampler: VP reverse diffusion driven by the exact
Gaussian prior score + DPS likelihood guidance (Chung et al. 2023) through pmwd. No NN.

This isolates the *diffusion sampling strategy* (anneal from the broad prior, gradually
guide to the data) vs Hamiltonian trajectories. The weakly-constrained low-k modes stay
near the prior (correct: broad posterior there); strongly-constrained modes get pulled
in -- the heterogeneous constraint strength that traps HMC is handled by construction.
Samples are INDEPENDENT (one per reverse run) so calibration stats are clean (ESS=n).

OPEN QUESTION = calibration: the DPS likelihood uses the point estimate s0_hat(s_t), which
can bias posterior WIDTH. We check it honestly with the same basis-projected z-score:
raw low-k std(z) ~ 1 = win; if mis-calibrated we learn the approximation is insufficient
and move to a learned score net (phase 2).

Reverse step (VP/DDPM, per noise level t, ablar_t = prod alpha):
  s0_hat   = sqrt(abar_t) * s_t                       # Tweedie under N(0,I) prior
  mean     = sqrt(alpha_t) * s_t                      # unconditional DDPM mean (prior=N(0,I))
  s_{t-1}  = mean + sqrt(beta_t)*z  -  zeta_t * grad_{s_t} ||g(s0_hat) - d||^2
  zeta_t   = zeta / (||g(s0_hat) - d|| + eps)         # DPS adaptive step
Outputs match the HMC/NUTS npz/trace format so wp2_pot_calib.py reads them unchanged.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import glob, time, argparse
import numpy as np
import jax, jax.numpy as jnp

from wp2_hybrid_scalable import (build_world, build_basis, load_test, mode_ess)

HERE = os.path.dirname(os.path.abspath(__file__))


def peak_gib():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3
    except Exception:
        return float("nan")


def make_schedule(T, beta_min=1e-4, beta_max=2e-2):
    """Linear VP/DDPM beta schedule -> alpha, abar arrays (index 1..T, 0 unused)."""
    betas = np.linspace(beta_min, beta_max, T)
    alphas = 1.0 - betas
    abars = np.cumprod(alphas)
    return betas, alphas, abars


def run_object(forward_density, conf, N, s_true, d_obs, sigma, P, Enp,
               T, zeta, n_samples, seed, beta_max=2e-2, batch=8):
    NCELL = N**3
    sig2 = float(sigma**2)
    betas, alphas, abars = make_schedule(T, beta_max=beta_max)

    # NOTE: misfit WITHOUT 1/sig2. The true likelihood grad carries 1/sig2 (~400 for
    # sigma~5%), which makes the DPS step explode -> S overflow -> NaN. Standard DPS
    # normalizes the step by ||g(s0)-d|| and absorbs the likelihood strength into the
    # tunable zeta; we follow that and set the effective likelihood temperature via zeta,
    # checking calibration empirically (z-score) rather than trusting the raw scale.
    def misfit(s):
        d = forward_density(s)
        return 0.5 * jnp.sum((d - d_obs) ** 2)
    val_grad = jax.jit(jax.value_and_grad(misfit))

    # one DPS reverse step for a batch of chains (vmap over the batch axis)
    @jax.jit
    def dps_step(S, key, abar_t, alpha_t, beta_t):
        sqrt_abar = jnp.sqrt(abar_t)
        S0 = sqrt_abar * S                                   # Tweedie s0_hat
        vals, grads = jax.vmap(lambda s0: val_grad(s0))(S0)  # (B,), (B,NCELL)
        grads = jnp.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)
        norm = jnp.sqrt(2.0 * vals) + 1e-8                   # ||g(s0)-d|| per chain
        zeta_t = zeta / norm                                 # DPS adaptive step
        z = jax.random.normal(key, S.shape)
        mean = jnp.sqrt(alpha_t) * S                         # unconditional DDPM mean (prior N(0,I))
        S_new = mean + jnp.sqrt(beta_t) * z - zeta_t[:, None] * grads
        S_new = jnp.clip(S_new, -10.0, 10.0)                 # safety: s~N(0,1), |s|>10 is overflow
        return S_new, vals

    key = jax.random.PRNGKey(seed)
    samples = []
    misfit_last = []
    n_done = 0
    t0 = time.time()
    while n_done < n_samples:
        B = min(batch, n_samples - n_done)
        key, k0 = jax.random.split(key)
        S = jax.random.normal(k0, (B, NCELL))                # start from prior N(0,I)
        for t in range(T, 0, -1):
            key, kt = jax.random.split(key)
            S, vals = dps_step(S, kt, abars[t - 1], alphas[t - 1], betas[t - 1])
        S.block_until_ready()
        samples.append(np.asarray(S))
        misfit_last.append(np.asarray(vals))
        n_done += B
        print(f"    [dps] {n_done}/{n_samples} samples | last-misfit "
              f"mean={float(np.mean(misfit_last[-1])):.3e} "
              f"({(time.time()-t0)/n_done:.1f}s/sample)", flush=True)

    S_all = np.concatenate(samples, 0)                       # (n_samples, NCELL)
    a_samp = S_all @ Enp.T                                   # (n_samples, P) basis projection
    return a_samp, S_all, float(np.mean(np.concatenate(misfit_last)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--nobj", type=int, default=2)
    ap.add_argument("--obj_start", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--P", type=int, default=12)
    ap.add_argument("--T", type=int, default=400, help="diffusion steps (reverse)")
    ap.add_argument("--zeta", type=float, default=0.5, help="DPS guidance strength")
    ap.add_argument("--beta_max", type=float, default=2e-2)
    ap.add_argument("--n_samples", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8, help="parallel reverse chains")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    os.makedirs(args.out, exist_ok=True)
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3 "
          f"T={args.T} zeta={args.zeta} n_samples={args.n_samples} batch={args.batch}")

    conf, cosmo, forward_density, forward_full = build_world(N)
    s_all, d_all, sig_all, vel_all, pot_all = load_test(args.data, NCELL)
    o0 = args.obj_start; o1 = min(o0 + args.nobj, s_all.shape[0])
    obj_idx = list(range(o0, o1))
    Enp = np.asarray(build_basis(N, args.P))
    print(f"[data] {args.data} test={s_all.shape[0]} obj, using {obj_idx}; P={args.P}")

    _sfx = f"_{args.tag}" if args.tag else ""
    Z_mean, Z_map, accs = [], [], []
    t0 = time.time()
    for o in obj_idx:
        to = time.time()
        a_samp, S_all, misfit = run_object(
            forward_density, conf, N, s_all[o], jnp.asarray(d_all[o]), sig_all[o],
            args.P, Enp, args.T, args.zeta, args.n_samples, seed=100 + o,
            beta_max=args.beta_max, batch=args.batch)
        hmc_mean, hmc_std = a_samp.mean(0), a_samp.std(0)
        a_true = Enp @ s_all[o]
        z_mean = (a_true - hmc_mean) / (hmc_std + 1e-12)
        Z_mean.append(z_mean); Z_map.append(z_mean); accs.append(0.0)
        ess = mode_ess(a_samp)
        np.save(os.path.join(args.out, f"wp2_trace_n{N}{_sfx}_obj{o}.npy"),
                a_samp.astype(np.float32))
        print(f"[obj {o}] misfit={misfit:.3e} |z_mean|={np.abs(z_mean).mean():.2f} "
              f"low-k[:6]std(z)={z_mean[:6].std():.2f} all-std(z)={z_mean.std():.2f} "
              f"ESS={ess.mean():.1f}(min {ess.min():.1f}/{a_samp.shape[0]}) "
              f"peakGPU={peak_gib():.1f}GiB obj_t={time.time()-to:.0f}s "
              f"tot={time.time()-t0:.0f}s", flush=True)
        np.savez(os.path.join(args.out, f"wp2_diff_n{N}{_sfx}.npz"),
                 Z_mean=np.array(Z_mean), Z_map=np.array(Z_map),
                 accs=np.array(accs), obj_idx=np.array(obj_idx[:len(Z_mean)]))

    Z_mean = np.array(Z_mean)
    print(f"\n[summary N={N}] nobj={len(obj_idx)} "
          f"pooled std(z_mean)={Z_mean.std():.3f} "
          f"low-k pooled std(z)={Z_mean[:, :6].std():.3f}", flush=True)
    print(f"[out] saved {os.path.join(args.out, f'wp2_diff_n{N}{_sfx}.npz')}")


if __name__ == "__main__":
    main()
