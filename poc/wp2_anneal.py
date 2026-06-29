#!/usr/bin/env python
"""CIRCLE WP2 -- Annealed (tempered) preconditioned Langevin posterior sampler.

WHY (after DPS failed): training-free Diffusion Posterior Sampling (prior-score +
likelihood guidance) does NOT fit this stiff, informative, nonlinear likelihood -- it
evaluates the likelihood at the prior-Tweedie point s0_hat=sqrt(abar)*S, which is garbage
at high noise, so the guidance is misdirected (misfit stuck ~1e6-2e7 vs noise floor ~955,
worsening with guidance strength). That is a known DPS limitation for informative
likelihoods.

This is the more appropriate diffusion-FAMILY method here: anneal the LIKELIHOOD
temperature beta from 0 to 1 and run preconditioned Langevin at each level, carrying an
ensemble of chains. Unlike DPS it always evaluates the TRUE likelihood at the ACTUAL
current state (never a garbage proxy), tempered by beta:
    U_beta(s) = beta * 0.5/sig2 * ||g(s)-d||^2 + 0.5 * ||s||^2
At beta=0 this is exactly the Gaussian prior N(0,I) (sample it directly); as beta->1 it
becomes the true posterior. Each level is only slightly stiffer than the last, so the
ensemble tracks the typical set continuously -- escaping the stiff low-k geometry that
traps single-temperature HMC/NUTS (fixed-L blow-up obj2=32.7; NUTS obj2=62, ESS~20).
For a Gaussian prior this is the exact analogue of a diffusion reverse process, but driven
by the EXACT gradient instead of a learned score (no training).

Preconditioning reuses the HMC Fourier-diagonal Gauss-Newton mass M (+ low-k clamp) built
at the MAP (loaded via --load_map, or a quick L-BFGS). Preconditioned overdamped Langevin
(MALA-style, here unadjusted ULA for speed; acceptance optional):
    s <- s - eps * M^{-1} grad U_beta(s) + sqrt(2 eps) * M^{-1/2} z
B chains run in parallel (vmap) -> B near-independent samples per object (ESS ~ B).
Outputs match the HMC/NUTS npz/trace format so wp2_pot_calib.py reads them unchanged.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import glob, time, argparse
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize

from wp2_hybrid_scalable import (build_world, build_basis, load_test, mode_ess)

HERE = os.path.dirname(os.path.abspath(__file__))


def peak_gib():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3
    except Exception:
        return float("nan")


def run_object(forward_density, conf, N, s_true, d_obs, sigma, P, Enp, n_probe,
               n_levels, steps_per_level, eps0, n_chains, seed, s_map_pre=None,
               lbfgs_iters=600, lowk_clamp=0, beta_floor=1e-3,
               polish_steps=0, eps_polish=0.01, pk_lambda=0.0):
    NCELL = N**3
    sig2 = float(sigma**2)

    if lowk_clamp > 0:
        _w = np.fft.fftfreq(N) * N
        _WX, _WY, _WZ = np.meshgrid(_w, _w, _w, indexing="ij")
        _r = np.sqrt(_WX**2 + _WY**2 + _WZ**2)
        clamp_mask = jnp.asarray((_r <= lowk_clamp) & (_r > 0))
    else:
        clamp_mask = None

    def _F(x):  return jnp.fft.fftn(x.reshape(N, N, N), norm="ortho")
    def _Fi(xk): return jnp.fft.ifftn(xk, norm="ortho").real.reshape(-1)
    def apply_kdiag(D, p): return _Fi(D * _F(p))

    def resid(s):                                   # data misfit (for grad / monitoring)
        d = forward_density(s)
        return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2)
    val_grad_resid = jax.jit(jax.value_and_grad(resid))

    # --- MAP (for the preconditioner only), reuse precomputed or quick L-BFGS ---
    def fg(x):
        v, g = val_grad_resid(jnp.asarray(x))
        return float(v + 0.5 * np.sum(x ** 2)), np.asarray(g + jnp.asarray(x), np.float64)
    if s_map_pre is not None:
        s_map = jnp.asarray(np.asarray(s_map_pre, np.float64))
        print(f"    [map] LOADED precomputed MAP", flush=True)
    else:
        s0 = 0.1 * np.random.default_rng(seed).standard_normal(NCELL)
        res = minimize(fg, s0, jac=True, method="L-BFGS-B",
                       options={"maxiter": lbfgs_iters, "ftol": 1e-12, "gtol": 1e-8})
        s_map = jnp.asarray(res.x)
        print(f"    [map] L-BFGS nit={res.nit} fun={res.fun:.3e}", flush=True)

    # --- Fourier-diagonal Gauss-Newton mass M (+ clamp), identical to HMC ---
    rng0 = np.random.default_rng(seed)
    _, vjp = jax.vjp(forward_density, s_map)
    acc = jnp.zeros((N, N, N))
    for _ in range(n_probe):
        z = jnp.asarray(rng0.standard_normal(NCELL), dtype=jnp.float64)
        acc = acc + jnp.abs(_F(vjp(z)[0])) ** 2
    M = acc / n_probe / sig2 + 1.0
    if clamp_mask is not None:
        M = jnp.where(clamp_mask, 1.0, M)
    Dinv = 1.0 / M; Dhalf_inv = 1.0 / jnp.sqrt(M)
    Minv = lambda p: apply_kdiag(Dinv, p)            # M^{-1} g
    Mhalf_inv = lambda z: apply_kdiag(Dhalf_inv, z)  # M^{-1/2} z

    # resid() has NO prior term; grad(resid) = (1/sig2) J^T(g-d). Prior grad (=s) added
    # separately in the sweep so we can temper only the likelihood by beta.
    grad_resid_only = jax.jit(lambda s: jax.grad(resid)(s))

    # --- optional soft power-spectrum penalty (pk_lambda>0) ---
    # In white-noise coords s~N(0,I), each k-shell of the orthonormal FFT has expected
    # power 1; the physical IC density delta=linear_modes(s)=sqrt(P(k))*FFT(s) then has
    # exactly the cosmology P(k). So penalizing the shell-averaged power of s toward 1 is
    # IDENTICAL to constraining delta's power spectrum to the cosmology. DC excluded. Kept
    # UNTEMPERED (a prior-shape term, like 0.5||s||^2): with small lambda it only bites where
    # the likelihood is weak (low-k / prior-fill), nudging shell variance to 1 without
    # overriding well-constrained modes. lambda=0 -> exactly the original sampler.
    if pk_lambda > 0:
        _kf = np.fft.fftfreq(N) * N
        _KX, _KY, _KZ = np.meshgrid(_kf, _kf, _kf, indexing="ij")
        _kbin = np.round(np.sqrt(_KX**2 + _KY**2 + _KZ**2)).astype(int).reshape(-1)
        nbin = int(_kbin.max()) + 1
        kbin_j = jnp.asarray(_kbin)
        counts = jnp.asarray(np.bincount(_kbin, minlength=nbin).astype(np.float64))
        def pk_penalty(s):
            sk = jnp.fft.fftn(s.reshape(N, N, N), norm="ortho").reshape(-1)
            power = jnp.abs(sk) ** 2
            shell = jax.ops.segment_sum(power, kbin_j, num_segments=nbin) / (counts + 1e-12)
            diff = (shell - 1.0).at[0].set(0.0)               # exclude DC
            return 0.5 * jnp.sum(diff ** 2)
        grad_pk = jax.jit(lambda s: jax.grad(pk_penalty)(s))
        print(f"    [pk] soft power-spectrum penalty ON: lambda={pk_lambda:.3e} "
              f"({nbin} k-shells, target=flat unit power)", flush=True)

    # geometric beta schedule 0(->floor) .. 1
    betas = np.concatenate([[0.0], np.geomspace(beta_floor, 1.0, n_levels)])
    # eps per level: shrink as beta grows (stiffer) ~ eps0 / (beta + floor)
    def _sweep(S, key, beta, eps, nsteps):
        def body(i, carry):
            S_, k_ = carry
            k_, kk = jax.random.split(k_)
            gres = jax.vmap(grad_resid_only)(S_)              # (B,NCELL) likelihood grad (1/sig2 inside)
            gU = beta * gres + S_                              # + prior grad
            if pk_lambda > 0:
                gU = gU + pk_lambda * jax.vmap(grad_pk)(S_)   # + untempered P(k) penalty grad
            z = jax.random.normal(kk, S_.shape)
            step = jax.vmap(Minv)(gU)
            noise = jax.vmap(Mhalf_inv)(z)
            S_ = S_ - eps * step + jnp.sqrt(2.0 * eps) * noise
            S_ = jnp.clip(S_, -12.0, 12.0)
            return (S_, k_)
        S, key = jax.lax.fori_loop(0, nsteps, body, (S, key))
        return S, key
    langevin_sweep = jax.jit(lambda S, key, beta, eps: _sweep(S, key, beta, eps, steps_per_level))
    # polish sweep at beta=1 with a small step: equilibrate to the SHARP posterior, pulling
    # misfit down to the noise floor (ULA at the per-level eps under-fits -> misfit ~10x floor).
    polish_sweep = jax.jit(lambda S, key, eps, n: _sweep(S, key, 1.0, eps, n))

    # Run chains in BATCHES (vmap within a batch, loop across batches). At N=128 the pmwd
    # forward+adjoint is ~40GiB per chain, so a single vmap over all chains OOMs; chain_batch
    # bounds peak memory. At N=32 chain_batch can = n_chains (one batch).
    def run_anneal(S, key, verbose=False):
        t0 = time.time()
        for lv in range(1, len(betas)):
            beta = float(betas[lv]); eps = eps0 / (1.0 + 4.0 * beta)
            key, kk = jax.random.split(key)
            S, _ = langevin_sweep(S, kk, beta, eps)
            if verbose and (lv % max(1, len(betas)//8) == 0 or lv == len(betas)-1):
                mf = float(jnp.mean(jax.vmap(resid)(S))) * sig2 * 2.0
                print(f"    [anneal lv {lv}/{len(betas)-1}] beta={beta:.3e} eps={eps:.2e} "
                      f"||g-d||^2~{mf:.3e} ({time.time()-t0:.0f}s)", flush=True)
        # polish at beta=1 with a shrinking step ladder to reach the noise floor
        for j, ef in enumerate([1.0, 0.3, 0.1]):
            if polish_steps <= 0:
                break
            key, kk = jax.random.split(key)
            S, _ = polish_sweep(S, kk, eps_polish * ef, polish_steps)
            if verbose:
                mf = float(jnp.mean(jax.vmap(resid)(S))) * sig2 * 2.0
                print(f"    [polish {j} eps={eps_polish*ef:.2e}] ||g-d||^2~{mf:.3e} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        return S

    key = jax.random.PRNGKey(seed + 11)
    cb = run_object.chain_batch if hasattr(run_object, "chain_batch") else n_chains
    cb = max(1, min(cb, n_chains))
    outs = []; n_done = 0; tA = time.time()
    while n_done < n_chains:
        b = min(cb, n_chains - n_done)
        key, k0, k1 = jax.random.split(key, 3)
        S0 = jax.random.normal(k0, (b, NCELL))                 # beta=0 -> exact prior
        Sb = run_anneal(S0, k1, verbose=(n_done == 0))
        Sb.block_until_ready(); outs.append(np.asarray(Sb)); n_done += b
        print(f"    [batch] {n_done}/{n_chains} chains done ({time.time()-tA:.0f}s)", flush=True)
    S_all = np.concatenate(outs, 0)
    a_samp = S_all @ Enp.T
    # misfit on up to cb chains only (vmap over all at N=128 would OOM)
    misfit = float(jnp.mean(jax.vmap(resid)(jnp.asarray(S_all[:cb])))) * sig2 * 2.0
    return a_samp, S_all, misfit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--nobj", type=int, default=2)
    ap.add_argument("--obj_start", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--load_map", default="")
    ap.add_argument("--lbfgs_iters", type=int, default=600)
    ap.add_argument("--P", type=int, default=12)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--levels", type=int, default=60, help="annealing temperature levels")
    ap.add_argument("--steps", type=int, default=20, help="Langevin steps per level")
    ap.add_argument("--eps0", type=float, default=0.05, help="base Langevin step")
    ap.add_argument("--chains", type=int, default=64, help="total chains = #samples")
    ap.add_argument("--chain_batch", type=int, default=0,
                    help="chains vmapped at once (0=all; set small at N=128 to bound GPU mem)")
    ap.add_argument("--lowk_clamp", type=int, default=0)
    ap.add_argument("--polish_steps", type=int, default=0,
                    help="extra Langevin steps at beta=1 (per eps-ladder rung) to reach the floor")
    ap.add_argument("--eps_polish", type=float, default=0.01, help="base polish step (laddered x1,0.3,0.1)")
    ap.add_argument("--pk_lambda", type=float, default=0.0,
                    help="soft power-spectrum penalty strength (0=off); pulls each k-shell of "
                         "s toward unit power = constrains delta to cosmology P(k)")
    # --- cosmology Theta (defaults = fiducial). Invert the SAME d_obs under different
    #     Theta to get p(s | d_obs, Theta): the cosmology-as-parameter PoC. ---
    ap.add_argument("--Omega_m", type=float, default=0.3)
    ap.add_argument("--A_s_1e9", type=float, default=2.0, help="primordial amplitude (~sigma8 knob)")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    os.makedirs(args.out, exist_ok=True)
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3 "
          f"levels={args.levels} steps={args.steps} eps0={args.eps0} chains={args.chains}")

    conf, cosmo, forward_density, forward_full = build_world(
        N, Omega_m=args.Omega_m, A_s_1e9=args.A_s_1e9)
    print(f"[cosmology] Omega_m={args.Omega_m} A_s_1e9={args.A_s_1e9} "
          f"(fiducial=0.3/2.0)", flush=True)
    s_all, d_all, sig_all, vel_all, pot_all = load_test(args.data, NCELL)
    o0 = args.obj_start; o1 = min(o0 + args.nobj, s_all.shape[0])
    obj_idx = list(range(o0, o1))
    Enp = np.asarray(build_basis(N, args.P))
    print(f"[data] {args.data} test={s_all.shape[0]} obj, using {obj_idx}; P={args.P}")

    if args.chain_batch > 0:
        run_object.chain_batch = args.chain_batch
    _sfx = f"_{args.tag}" if args.tag else ""
    Z_mean, accs = [], []
    t0 = time.time()
    for o in obj_idx:
        to = time.time()
        s_map_pre = None
        if args.load_map:
            mp = f"{args.load_map}_obj{o}.npy"; s_map_pre = np.load(mp)
            print(f"  [load_map] {mp}", flush=True)
        a_samp, S_all, misfit = run_object(
            forward_density, conf, N, s_all[o], jnp.asarray(d_all[o]), sig_all[o],
            args.P, Enp, args.probes, args.levels, args.steps, args.eps0, args.chains,
            seed=100 + o, s_map_pre=s_map_pre, lbfgs_iters=args.lbfgs_iters,
            lowk_clamp=args.lowk_clamp, polish_steps=args.polish_steps,
            eps_polish=args.eps_polish, pk_lambda=args.pk_lambda)
        hmc_mean, hmc_std = a_samp.mean(0), a_samp.std(0)
        a_true = Enp @ s_all[o]
        z_mean = (a_true - hmc_mean) / (hmc_std + 1e-12)
        Z_mean.append(z_mean); accs.append(0.0)
        ess = mode_ess(a_samp)
        nf = 0.5 * float(sig_all[o]) ** 2 * NCELL
        np.save(os.path.join(args.out, f"wp2_trace_n{N}{_sfx}_obj{o}.npy"),
                a_samp.astype(np.float32))
        print(f"[obj {o}] ||g-d||^2={misfit:.3e} (noisefloor~{2*nf:.3e}) "
              f"|z_mean|={np.abs(z_mean).mean():.2f} "
              f"low-k[:6]std(z)={z_mean[:6].std():.2f} all-std(z)={z_mean.std():.2f} "
              f"ESS={ess.mean():.1f}(min {ess.min():.1f}/{a_samp.shape[0]}) "
              f"peakGPU={peak_gib():.1f}GiB obj_t={time.time()-to:.0f}s "
              f"tot={time.time()-t0:.0f}s", flush=True)
        np.savez(os.path.join(args.out, f"wp2_diff_n{N}{_sfx}.npz"),
                 Z_mean=np.array(Z_mean), Z_map=np.array(Z_mean),
                 accs=np.array(accs), obj_idx=np.array(obj_idx[:len(Z_mean)]))

    Z_mean = np.array(Z_mean)
    print(f"\n[summary N={N}] nobj={len(obj_idx)} pooled std(z)={Z_mean.std():.3f} "
          f"low-k pooled std(z)={Z_mean[:, :6].std():.3f}", flush=True)
    print(f"[out] saved {os.path.join(args.out, f'wp2_diff_n{N}{_sfx}.npz')}")


if __name__ == "__main__":
    main()
