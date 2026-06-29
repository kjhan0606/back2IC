#!/usr/bin/env python
"""CIRCLE WP2 -- NUTS sampler PoC (apples-to-apples vs fixed-L preconditioned HMC).

The v_los and full-grid-potential verdicts both showed the low-k posterior
over-confidence is SAMPLING-limited, not information-limited: the fixed trajectory
length L=round(traj/eps) under-converges the slowest (low-k) directions (tiny ESS,
raw std(z) inflation that only out-of-sample LOO rescaling masks). This script tests
the prescribed fix -- replace the hand-rolled fixed-L HMC with NUTS, which chooses the
trajectory length adaptively per step (tree doubling until a U-turn).

To isolate the sampler, EVERYTHING else is identical to wp2_hybrid_scalable.py:
  - same forward model / likelihood (density, optional v_los / potential),
  - same MAP start (reuse precomputed via --load_map, else L-BFGS),
  - same Fourier-diagonal Gauss-Newton mass M (+ low-k clamp) as the preconditioner.
We whiten with that mass (s = M^{-1/2} u) so the geometry is ~isotropic, then run
blackjax NUTS with Stan-style window adaptation (step size + residual diagonal mass)
in u-space. Only the sampler differs: fixed-L leapfrog -> adaptive NUTS.

Outputs match the HMC npz/trace format (Z_mean, Z_map, accs; a_samp trace) so
wp2_pot_calib.py / wp2_pot_convdiag.py read them unchanged. Decisive metrics added:
RAW (un-rescaled) low-k std(z) -> ~1 means the sampler was the bottleneck; low-k ESS;
mean NUTS tree depth / integration steps (reveals how long trajectories really need to
be -> how badly fixed-L undershot); divergence count.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import glob, time, argparse
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
import blackjax

from wp2_hybrid_scalable import (build_world, build_basis, load_test, mode_ess)
from circle_los import predict_vlos, velocity_potential

HERE = os.path.dirname(os.path.abspath(__file__))


def peak_gib():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3
    except Exception:
        return float("nan")


def run_object(N, forward_density, forward_full, conf, s_true, d_obs, sigma, s_warm, P,
               n_probe, warmup, samples, seed, s_map_pre=None, lbfgs_iters=600,
               lowk_clamp=0, max_doublings=10, target_accept=0.8,
               vel=None, pot=None):
    NCELL = N**3
    sig2 = float(sigma**2)
    use_vel = vel is not None
    if use_vel:
        v_gidx = jnp.asarray(vel["gidx"]); v_xg = jnp.asarray(vel["xg"])
        v_obs = jnp.asarray(vel["v_obs"]); sigv2 = float(vel["sigma_v"]) ** 2
        print(f"    [vel] sparse v_los ON: n_gal={v_obs.shape[0]}", flush=True)
    use_pot = pot is not None
    if use_pot:
        phi_obs = jnp.asarray(pot["pot_obs"]); sigp2 = float(pot["sigma_pot"]) ** 2
        print(f"    [pot] full-grid potential ON: sigma_pot={float(pot['sigma_pot']):.3e}", flush=True)

    # --- low-k clamp mask (identical to HMC): low-k modes get prior mass (=1) ---
    if lowk_clamp > 0:
        _w = np.fft.fftfreq(N) * N
        _WX, _WY, _WZ = np.meshgrid(_w, _w, _w, indexing="ij")
        _r = np.sqrt(_WX**2 + _WY**2 + _WZ**2)
        clamp_mask = jnp.asarray((_r <= lowk_clamp) & (_r > 0))
        print(f"    [lowk_clamp] rcut={lowk_clamp} -> "
              f"{int(np.sum((_r<=lowk_clamp)&(_r>0)))} modes at prior mass", flush=True)
    else:
        clamp_mask = None

    def _F(x):  return jnp.fft.fftn(x.reshape(N, N, N), norm="ortho")
    def _Fi(xk): return jnp.fft.ifftn(xk, norm="ortho").real.reshape(-1)
    def apply_kdiag(D, p): return _Fi(D * _F(p))

    def neg_log_post(s):
        if use_vel or use_pot:
            d, ptcl = forward_full(s)
            nlp = 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)
            if use_vel:
                vp = predict_vlos(ptcl, v_gidx, v_xg, conf)
                nlp = nlp + 0.5 / sigv2 * jnp.sum((vp - v_obs) ** 2)
            if use_pot:
                phi = velocity_potential(ptcl, conf, N).reshape(-1)
                nlp = nlp + 0.5 / sigp2 * jnp.sum((phi - phi_obs) ** 2)
            return nlp
        d = forward_density(s)
        return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)

    val_grad = jax.jit(jax.value_and_grad(neg_log_post))
    grad_nlp = jax.jit(jax.grad(neg_log_post))

    # --- MAP (reuse precomputed or L-BFGS), identical to HMC path ---
    def fg(x):
        v, g = val_grad(jnp.asarray(x)); return float(v), np.asarray(g, np.float64)
    if s_map_pre is not None:
        s_map = jnp.asarray(np.asarray(s_map_pre, np.float64))
        print(f"    [lbfgs] LOADED precomputed MAP |grad|="
              f"{float(np.linalg.norm(fg(np.asarray(s_map))[1])):.3e}", flush=True)
    else:
        s0 = np.asarray(s_warm, np.float64) \
            + 0.1 * np.random.default_rng(seed).standard_normal(NCELL)
        res = minimize(fg, s0, jac=True, method="L-BFGS-B",
                       options={"maxiter": lbfgs_iters, "ftol": 1e-12, "gtol": 1e-8})
        print(f"    [lbfgs] nit={res.nit} fun={res.fun:.3e} "
              f"|grad|={np.linalg.norm(res.jac):.3e} success={res.success}", flush=True)
        s_map = jnp.asarray(res.x)

    # --- Fourier-diagonal Gauss-Newton mass M (+ low-k clamp), identical to HMC ---
    rng0 = np.random.default_rng(seed)
    _, vjp = jax.vjp(forward_density, s_map)
    acc = jnp.zeros((N, N, N))
    for _ in range(n_probe):
        z = jnp.asarray(rng0.standard_normal(NCELL), dtype=jnp.float64)
        acc = acc + jnp.abs(_F(vjp(z)[0])) ** 2
    M = acc / n_probe / sig2 + 1.0
    if clamp_mask is not None:
        M = jnp.where(clamp_mask, 1.0, M)
    Dhalf = jnp.sqrt(M); invDhalf = 1.0 / Dhalf

    # whitened coords: s = M^{-1/2} u  (so the GN Hessian ~= I in u)
    to_s = jax.jit(lambda u: apply_kdiag(invDhalf, u))
    to_u = jax.jit(lambda s: apply_kdiag(Dhalf, s))
    # NUTS maximizes logdensity. Do NOT pre-jit: blackjax differentiates this fn and
    # jits the composite (grad-INSIDE-jit). Pre-jitting -> grad-OF-jit, which breaks
    # pmwd's custom Particles pytree unflatten under tracing (int16[Np,3] aval string).
    to_s_raw = lambda u: apply_kdiag(invDhalf, u)
    logdensity = lambda u: -neg_log_post(to_s_raw(u))

    u_map = to_u(jnp.asarray(s_map))

    # --- blackjax NUTS + Stan-style window adaptation (step size + diagonal mass) ---
    key = jax.random.PRNGKey(seed + 7)
    k_warm, k_samp = jax.random.split(key)
    adapt = blackjax.window_adaptation(
        blackjax.nuts, logdensity, is_mass_matrix_diagonal=True,
        target_acceptance_rate=target_accept,
        max_num_doublings=max_doublings, progress_bar=False)
    t_w = time.time()
    (last_state, params), _ = adapt.run(k_warm, u_map, num_steps=warmup)
    step_size = float(params["step_size"])
    print(f"    [nuts warmup] {warmup} steps in {time.time()-t_w:.0f}s -> "
          f"step_size={step_size:.4f}", flush=True)

    kernel = blackjax.nuts(logdensity, **params).step

    @jax.jit
    def one_step(state, rk):
        state, info = kernel(rk, state)
        return state, (state.position, info.acceptance_rate,
                       info.is_divergent, info.num_integration_steps)

    keys = jax.random.split(k_samp, samples)
    t_s = time.time()
    state = last_state
    U_samp = np.empty((samples, NCELL))
    accs = np.empty(samples); divs = np.empty(samples); nsteps = np.empty(samples)
    for i in range(samples):
        state, (pos, ar, isdiv, nint) = one_step(state, keys[i])
        U_samp[i] = np.asarray(pos)
        accs[i] = float(ar); divs[i] = float(isdiv); nsteps[i] = float(nint)
        if i < 3 or i == samples - 1:
            print(f"    [nuts samp {i:3d}/{samples}] a={accs[i]:.2f} "
                  f"nint={int(nsteps[i])} div={int(divs[i])} "
                  f"({(time.time()-t_s)/(i+1):.1f}s/it)", flush=True)
    # map whitened samples back to s
    S_samp = np.asarray(jax.vmap(to_s)(jnp.asarray(U_samp)))
    print(f"    [nuts] sampling {samples} steps in {time.time()-t_s:.0f}s | "
          f"acc={accs.mean():.2f} div={int(divs.sum())} "
          f"mean_nint={nsteps.mean():.0f} max_nint={int(nsteps.max())}", flush=True)
    return (np.asarray(s_map), S_samp, accs.mean(), step_size,
            nsteps.mean(), int(divs.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--nobj", type=int, default=2)
    ap.add_argument("--obj_start", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--load_map", default="",
                    help="dir+prefix: loads {load_map}_obj{o}.npy, skips L-BFGS")
    ap.add_argument("--lbfgs_iters", type=int, default=600)
    ap.add_argument("--save_trace", action="store_true")
    ap.add_argument("--P", type=int, default=12)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--lowk_clamp", type=int, default=0)
    ap.add_argument("--max_doublings", type=int, default=10,
                    help="NUTS max tree depth (2^d leapfrog cap); lower at N=128 for cost")
    ap.add_argument("--target_accept", type=float, default=0.8)
    ap.add_argument("--use-vel", type=int, default=0)
    ap.add_argument("--use-pot", type=int, default=0)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    os.makedirs(args.out, exist_ok=True)
    print(f"[env] jax {jax.__version__} blackjax {blackjax.__version__} "
          f"dev={jax.devices()[0]} | grid={N}^3")

    conf, cosmo, forward_density, forward_full = build_world(N)
    fwd = jax.jit(forward_density)
    s_all, d_all, sig_all, vel_all, pot_all = load_test(args.data, NCELL)
    if args.use_vel and vel_all is None:
        raise SystemExit("--use-vel 1 but data has no v_obs keys")
    if args.use_pot and pot_all is None:
        raise SystemExit("--use-pot 1 but data has no pot_obs keys")
    print(f"[obs] use_vel={args.use_vel} use_pot={args.use_pot}")

    o0 = args.obj_start; o1 = min(o0 + args.nobj, s_all.shape[0])
    obj_idx = list(range(o0, o1))
    Enp = np.asarray(build_basis(N, args.P))
    print(f"[data] {args.data} test={s_all.shape[0]} obj, using {obj_idx}; P={args.P}; "
          f"warmup={args.warmup} samples={args.samples} max_doublings={args.max_doublings}")

    _sfx = f"_{args.tag}" if args.tag else ""
    Z_mean, Z_map, accs_all = [], [], []
    t0 = time.time()
    for o in obj_idx:
        to = time.time()
        s_map_pre = None
        if args.load_map:
            mp = f"{args.load_map}_obj{o}.npy"
            s_map_pre = np.load(mp); print(f"  [load_map] {mp}", flush=True)
        vel_o = None
        if args.use_vel and vel_all is not None:
            vel_o = dict(gidx=vel_all["gidx"][o], xg=vel_all["xg"][o],
                         v_obs=vel_all["v_obs"][o], sigma_v=vel_all["sigma_v"][o])
        pot_o = None
        if args.use_pot and pot_all is not None:
            pot_o = dict(pot_obs=pot_all["pot_obs"][o], sigma_pot=pot_all["sigma_pot"][o])
        s_map, samp, acc, eps, mean_nint, ndiv = run_object(
            N, forward_density, forward_full, conf, jnp.asarray(s_all[o]),
            jnp.asarray(d_all[o]), sig_all[o], np.zeros(NCELL), args.P, args.probes,
            args.warmup, args.samples, seed=100 + o, s_map_pre=s_map_pre,
            lbfgs_iters=args.lbfgs_iters, lowk_clamp=args.lowk_clamp,
            max_doublings=args.max_doublings, target_accept=args.target_accept,
            vel=vel_o, pot=pot_o)
        a_samp = samp @ Enp.T
        hmc_mean, hmc_std = a_samp.mean(0), a_samp.std(0)
        a_true = Enp @ s_all[o]; a_map = Enp @ np.asarray(s_map)
        z_mean = (a_true - hmc_mean) / (hmc_std + 1e-12)
        z_map = (a_true - a_map) / (hmc_std + 1e-12)
        Z_mean.append(z_mean); Z_map.append(z_map); accs_all.append(acc)
        ess = mode_ess(a_samp)
        if args.save_trace:
            np.save(os.path.join(args.out, f"wp2_trace_n{N}{_sfx}_obj{o}.npy"),
                    a_samp.astype(np.float32))
        print(f"[obj {o}] acc={acc:.2f} eps={eps:.3f} mean_nint={mean_nint:.0f} "
              f"div={ndiv} |z_mean|={np.abs(z_mean).mean():.2f} "
              f"low-k[:6]std(z)={z_mean[:6].std():.2f} "
              f"ESS={ess.mean():.1f}(min {ess.min():.1f}/{a_samp.shape[0]}) "
              f"peakGPU={peak_gib():.1f}GiB obj_t={time.time()-to:.0f}s "
              f"tot={time.time()-t0:.0f}s", flush=True)
        np.savez(os.path.join(args.out, f"wp2_nuts_n{N}{_sfx}.npz"),
                 Z_mean=np.array(Z_mean), Z_map=np.array(Z_map),
                 accs=np.array(accs_all), obj_idx=np.array(obj_idx[:len(Z_mean)]))

    Z_mean = np.array(Z_mean)
    print(f"\n[summary N={N}] nobj={len(obj_idx)} mean_acc={np.mean(accs_all):.2f} "
          f"pooled std(z_mean)={Z_mean.std():.3f} "
          f"low-k pooled std(z)={Z_mean[:, :6].std():.3f} "
          f"PEAK GPU={peak_gib():.1f} GiB", flush=True)
    outp = os.path.join(args.out, f"wp2_nuts_n{N}{_sfx}.npz")
    print(f"[out] saved {outp}")


if __name__ == "__main__":
    main()
