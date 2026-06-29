#!/usr/bin/env python
"""CIRCLE WP2 -- N-parameterized scalable hybrid HMC (warm-start -> preconditioned HMC).

Generalization of wp2_hybrid_n32.py to arbitrary grid size N. Same physics and the same
Fourier-diagonal Gauss-Newton mass matrix, estimated matrix-free with Hutchinson probes
(no N x N matrix is ever formed, so it scales to 128^3). The warm-start is the amortized
CNN posterior mean when a prediction file is given (--warm), otherwise a zero seed refined
by L-BFGS to the MAP (enough for a memory/timing de-risk run).

This script reports PEAK GPU memory so we can check, at N=64, whether the reverse-mode
adjoint through the pmwd PM solver will fit at N=128 before committing the expensive run.

De-risk (N=64, 2 objects, no trained CNN):
  srun -p h200,h100,a100,a40 --gres=gpu:1 -c 8 -t 01:00:00 -J hyb64 \
      $CIRCLE_PY -u wp2_hybrid_scalable.py --N 64 --data ./data64 --nobj 2
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import glob, time, argparse
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)
from circle_los import predict_vlos, velocity_potential

HERE = os.path.dirname(os.path.abspath(__file__))


def peak_gib():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3
    except Exception:
        return float("nan")


def build_world(N, Omega_m=0.3, A_s_1e9=2.0, n_s=0.96, h=0.7):
    """Build pmwd world. Cosmology is parametric (defaults = fiducial SimpleLCDM) so the
    same observed density can be inverted under DIFFERENT cosmologies Theta: posterior
    p(s | d_obs, Theta). Omega_m and A_s_1e9 (~amplitude/sigma8) are the main knobs."""
    conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                         float_dtype=jnp.float64)
    cosmo = boltzmann(SimpleLCDM(conf, Omega_m=Omega_m, A_s_1e9=A_s_1e9,
                                 n_s=n_s, h=h), conf)

    def forward_density(s):
        lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
        ptcl, obs = lpt(lin, cosmo, conf)
        ptcl, obs = nbody(ptcl, obs, cosmo, conf)
        return scatter(ptcl, conf).reshape(-1)

    def forward_full(s):
        lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
        ptcl, obs = lpt(lin, cosmo, conf)
        ptcl, obs = nbody(ptcl, obs, cosmo, conf)
        return scatter(ptcl, conf).reshape(-1), ptcl   # density + particles (v_los)

    return conf, cosmo, forward_density, forward_full


def build_basis(N, P):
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


def load_test(data_dir, NCELL):
    f = sorted(glob.glob(os.path.join(data_dir, "test", "shard_*.npz")))[0]
    z = np.load(f)
    vel = None
    if "v_obs" in z.files:                       # sparse galaxy v_los present
        vel = dict(gidx=z["gidx"].astype(np.int64),
                   xg=z["xg"].astype(np.float64),
                   v_obs=z["v_obs"].astype(np.float64),
                   sigma_v=z["sigma_v"].astype(np.float64))
    pot = None
    if "pot_obs" in z.files:                      # full-grid velocity potential present
        pot = dict(pot_obs=z["pot_obs"].astype(np.float64).reshape(-1, NCELL),
                   sigma_pot=z["sigma_pot"].astype(np.float64))
    return (z["s"].astype(np.float64).reshape(-1, NCELL),
            z["d_obs"].astype(np.float64).reshape(-1, NCELL),
            z["sigma"].astype(np.float64), vel, pot)


def mode_ess(a_samp):
    """Effective sample size per column (mode) via integrated autocorrelation time.
    tau = 1 + 2*sum_k rho_k (truncated at first negative rho); ESS = n / tau.
    A tiny ESS in the low-k modes means the chain isn't mixing there, so the
    posterior std (and thus z) is unreliable regardless of global acceptance."""
    n, P = a_samp.shape
    x = a_samp - a_samp.mean(0)
    out = np.empty(P)
    for j in range(P):
        v = x[:, j]; var = np.dot(v, v) / n
        if var <= 0:
            out[j] = 1.0; continue
        tau = 1.0
        for k in range(1, n):
            rho = np.dot(v[:-k], v[k:]) / (n * var)
            if rho <= 0:
                break
            tau += 2.0 * rho
        out[j] = n / tau
    return out


def run_object(N, forward_density, s_true, d_obs, sigma, s_warm, P,
               n_probe, warmup, samples, traj, seed, s_map_pre=None,
               lbfgs_iters=600, pmap_iters=0, map_save_path=None, map_only=False,
               l_cap=0, lowk_clamp=0, forward_full=None, conf=None, vel=None, pot=None):
    NCELL = N**3
    sig2 = float(sigma**2)
    # optional sparse galaxy v_los likelihood term (FINAL->IC large-scale boost)
    use_vel = vel is not None and forward_full is not None
    if use_vel:
        v_gidx = jnp.asarray(vel["gidx"]); v_xg = jnp.asarray(vel["xg"])
        v_obs = jnp.asarray(vel["v_obs"]); sigv2 = float(vel["sigma_v"]) ** 2
        print(f"    [vel] sparse v_los ON: n_gal={v_obs.shape[0]} sigma_v={float(vel['sigma_v']):.3e}", flush=True)
    # optional full-grid velocity-potential likelihood term (low-k oracle observable)
    use_pot = pot is not None and forward_full is not None
    if use_pot:
        phi_obs = jnp.asarray(pot["pot_obs"]); sigp2 = float(pot["sigma_pot"]) ** 2
        print(f"    [pot] full-grid velocity potential ON: sigma_pot={float(pot['sigma_pot']):.3e}", flush=True)

    # Low-k mass clamp: the Gauss-Newton mass M is huge at low-k (PM forward is very
    # sensitive there), so leapfrog barely moves the P lowest-k *measured* modes ->
    # near-zero ESS regardless of chain length (proven 2026-06-08). Setting those
    # modes' mass back to the prior scale (=1) lets HMC move them at the well-scaled
    # whitened-prior rate, restoring their mixing. Excludes DC (mode 0).
    if lowk_clamp > 0:
        _w = np.fft.fftfreq(N) * N
        _WX, _WY, _WZ = np.meshgrid(_w, _w, _w, indexing="ij")
        _r = np.sqrt(_WX**2 + _WY**2 + _WZ**2)
        clamp_mask = jnp.asarray((_r <= lowk_clamp) & (_r > 0))
        print(f"    [lowk_clamp] rcut={lowk_clamp} -> {int(np.sum((_r<=lowk_clamp)&(_r>0)))} "
              f"modes set to prior mass", flush=True)
    else:
        clamp_mask = None

    def _F(x):
        return jnp.fft.fftn(x.reshape(N, N, N), norm="ortho")

    def _Fi(xk):
        return jnp.fft.ifftn(xk, norm="ortho").real.reshape(-1)

    def apply_kdiag(D, p):
        return _Fi(D * _F(p))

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

    grad_nlp = jax.jit(jax.grad(neg_log_post))
    val_grad = jax.jit(jax.value_and_grad(neg_log_post))
    U = lambda x: float(neg_log_post(x))

    def fg(x):
        v, g = val_grad(jnp.asarray(x)); return float(v), np.asarray(g, np.float64)
    if s_map_pre is not None:
        # reuse a precomputed MAP (HMC-only tuning: skip the ~1h L-BFGS)
        s_map = jnp.asarray(np.asarray(s_map_pre, np.float64))
        gnorm = float(np.linalg.norm(fg(np.asarray(s_map))[1]))
        print(f"    [lbfgs] LOADED precomputed MAP |grad|={gnorm:.3e}", flush=True)
    else:
        # L-BFGS must NOT start at exactly s=0 (or a ~zero CNN warm-start): zero
        # displacement -> uniform PM density -> degenerate point where reverse-mode AD
        # gives a ~zero-descent gradient and the line search dies at nit=0. A small
        # noise floor escapes it while preserving any real structure in s_warm.
        s0 = np.asarray(s_warm, np.float64) \
            + 0.1 * np.random.default_rng(seed).standard_normal(NCELL)
        res = minimize(fg, s0, jac=True, method="L-BFGS-B",
                       options={"maxiter": lbfgs_iters, "ftol": 1e-12, "gtol": 1e-8})
        gnorm = float(np.linalg.norm(res.jac))
        print(f"    [lbfgs] nit={res.nit} fun={res.fun:.3e} |grad|={gnorm:.3e} "
              f"success={res.success}", flush=True)
        s_map = jnp.asarray(res.x)

    rng0 = np.random.default_rng(seed)

    def build_prec(s_point, clamp=False):
        """Fourier-diagonal Gauss-Newton mass matrix M ~= diag(J^T J)/sig2 + I,
        estimated matrix-free with Hutchinson probes at s_point. With clamp=True,
        low-k modes are reset to the prior mass (=1) so HMC can mix them."""
        _, vjp = jax.vjp(forward_density, s_point)
        acc = jnp.zeros((N, N, N))
        for _ in range(n_probe):
            z = jnp.asarray(rng0.standard_normal(NCELL), dtype=jnp.float64)
            acc = acc + jnp.abs(_F(vjp(z)[0])) ** 2
        M = acc / n_probe / sig2 + 1.0
        if clamp and clamp_mask is not None:
            M = jnp.where(clamp_mask, 1.0, M)
        return M, 1.0 / M

    # --- whitened-coordinate MAP refine: run L-BFGS in u = M^{1/2} s coordinates,
    # where the Gauss-Newton Hessian ~= I, so the robust scipy line search converges
    # deep (low |grad|) fast WITHOUT the zig-zag of hand-rolled preconditioned GD.
    # A tighter MAP improves calibration (z tracks |grad|) and keeps s_map a genuine
    # minimum that HMC likes. ---
    if pmap_iters > 0:
        Mw, _ = build_prec(s_map)
        Dhalf_w = jnp.sqrt(Mw); invDhalf_w = 1.0 / Dhalf_w
        to_s = jax.jit(lambda u: apply_kdiag(invDhalf_w, u))   # s = M^{-1/2} u
        to_u = jax.jit(lambda s: apply_kdiag(Dhalf_w, s))      # u = M^{1/2}  s

        def hg(u):
            s_ = to_s(jnp.asarray(u))
            v, g = val_grad(s_)
            gu = apply_kdiag(invDhalf_w, g)   # chain rule (diagonal is self-adjoint)
            return float(v), np.asarray(gu, np.float64)
        u0 = np.asarray(to_u(s_map), np.float64)
        resw = minimize(hg, u0, jac=True, method="L-BFGS-B",
                        options={"maxiter": pmap_iters, "ftol": 1e-12, "gtol": 1e-8})
        s_map = to_s(jnp.asarray(resw.x))
        gn = float(jnp.linalg.norm(grad_nlp(s_map)))
        print(f"    [wmap] nit={resw.nit} fun={resw.fun:.3e} |grad_s|={gn:.3e} "
              f"success={resw.success}", flush=True)

    # persist the refined MAP immediately so an HMC-only rerun can reuse it (the
    # whitened refine costs real time; a wall-timeout in HMC must not waste it).
    if map_save_path is not None:
        np.save(map_save_path, np.asarray(s_map, np.float32))
        print(f"    [map_save] {map_save_path}", flush=True)
    if map_only:
        return s_map, None, float("nan"), float("nan"), 0

    M, Dinv = build_prec(s_map, clamp=True)
    Dhalf = jnp.sqrt(M)
    Minv = jax.jit(lambda p: apply_kdiag(Dinv, p))
    Mhalf = jax.jit(lambda z: apply_kdiag(Dhalf, z))

    @jax.jit
    def leapfrog(s, p, eps, L):
        p = p - 0.5 * eps * grad_nlp(s)
        def body(i, sp):
            s_, p_ = sp
            s_ = s_ + eps * Minv(p_)
            p_ = p_ - eps * grad_nlp(s_)
            return (s_, p_)
        s, p = jax.lax.fori_loop(0, L - 1, body, (s, p))
        s = s + eps * Minv(p)
        p = p - 0.5 * eps * grad_nlp(s)
        return s, p

    kinetic = lambda p: 0.5 * float(jnp.dot(p, Minv(p)))

    def find_eps(s0, rng):
        eps = 0.2
        p = Mhalf(jnp.asarray(rng.standard_normal(NCELL)))
        H0 = U(s0) + kinetic(p)
        s1, p1 = leapfrog(s0, p, eps, 1)
        a = np.exp(H0 - (U(s1) + kinetic(p1)))
        d = 1.0 if a > 0.6 else -1.0
        for _ in range(25):
            eps *= 2.0 ** d
            s1, p1 = leapfrog(s0, p, eps, 1)
            a = np.exp(H0 - (U(s1) + kinetic(p1)))
            if (d == 1.0 and a < 0.6) or (d == -1.0 and a > 0.6):
                break
        return eps

    def cap_L(Lraw):
        return int(min(l_cap, Lraw)) if l_cap > 0 else int(Lraw)

    rng = np.random.default_rng(seed + 1)
    eps0 = find_eps(s_map, rng)
    L = cap_L(max(4, round(traj / eps0)))
    print(f"    [hmc] eps0={eps0:.4f} L={L} (l_cap={l_cap}) "
          f"warmup={warmup} samples={samples}", flush=True)

    mu = np.log(10 * eps0); logeps = np.log(eps0); logeps_bar = 0.0
    Hbar = 0.0; gamma = 0.05; t0 = 10.0; kappa = 0.75; target = 0.7

    s = jnp.asarray(s_map); n_acc = 0; sm = []
    for t in range(warmup + samples):
        tic = time.time()
        if t == warmup:
            eps = float(np.exp(logeps_bar)); L = cap_L(max(4, round(traj / eps)))
        eps = np.exp(logeps) if t < warmup else eps
        p = Mhalf(jnp.asarray(rng.standard_normal(NCELL)))
        H0 = U(s) + kinetic(p)
        s_new, p_new = leapfrog(s, p, eps, L)
        Hn = U(s_new) + kinetic(p_new)
        dH = H0 - Hn
        alpha = 0.0 if not np.isfinite(Hn) else float(min(1.0, np.exp(min(0.0, dH))))
        accepted = np.isfinite(Hn) and np.log(rng.uniform()) < dH
        if accepted:
            s = s_new
            if t >= warmup:
                n_acc += 1
        if t < warmup:
            m = t + 1.0
            Hbar = (1 - 1 / (m + t0)) * Hbar + (target - alpha) / (m + t0)
            logeps = mu - np.sqrt(m) / gamma * Hbar
            eta = m ** (-kappa)
            logeps_bar = eta * logeps + (1 - eta) * logeps_bar
        else:
            sm.append(np.asarray(s))
        phase = "warm" if t < warmup else "samp"
        print(f"    [hmc {phase} {t:3d}/{warmup+samples}] eps={float(eps):.4f} L={L} "
              f"dH={float(dH):+.2e} a={alpha:.2f} {'ACC' if accepted else 'rej'} "
              f"({time.time()-tic:.1f}s)", flush=True)
    return s_map, np.stack(sm), n_acc / samples, eps, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--warm", default="", help="CNN pred npz (key 'pred'); empty -> zeros")
    ap.add_argument("--nobj", type=int, default=2)
    ap.add_argument("--obj_start", type=int, default=0,
                    help="first test-object index (for sharding across GPUs)")
    ap.add_argument("--tag", default="", help="output filename suffix for shards")
    ap.add_argument("--save_map", action="store_true",
                    help="dump the converged MAP (.npy) for later HMC-only tuning")
    ap.add_argument("--load_map", default="",
                    help="dir+prefix of precomputed MAPs: loads {load_map}_obj{o}.npy "
                         "and skips L-BFGS (HMC-only tuning)")
    ap.add_argument("--lbfgs_iters", type=int, default=600)
    ap.add_argument("--pmap_iters", type=int, default=0,
                    help="preconditioned MAP-refine steps after L-BFGS (0=off)")
    ap.add_argument("--save_trace", action="store_true",
                    help="dump the P-mode HMC sample trace (.npy) for ESS/autocorr analysis")
    ap.add_argument("--map_only", action="store_true",
                    help="compute+save the refined MAP then exit (skip HMC); "
                         "pairs with --save_map for a fast MAP-baking stage")
    ap.add_argument("--P", type=int, default=12)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--samples", type=int, default=80)
    ap.add_argument("--traj", type=float, default=2.0)
    ap.add_argument("--L_cap", type=int, default=0,
                    help="cap HMC leapfrog steps per trajectory (0=off); bounds cost "
                         "when dual-averaging drives eps small -> L=round(traj/eps) huge")
    ap.add_argument("--lowk_clamp", type=int, default=0,
                    help="reset HMC mass to prior (=1) for Fourier modes with integer "
                         "radius <= this (0=off); unfreezes low-k mixing (ESS fix)")
    ap.add_argument("--use-vel", type=int, default=0,
                    help="1=add sparse galaxy v_los likelihood term (needs v keys in data)")
    ap.add_argument("--use-pot", type=int, default=0,
                    help="1=add full-grid velocity-potential likelihood term (needs pot_obs in data)")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3")

    conf, cosmo, forward_density, forward_full = build_world(N)
    fwd = jax.jit(forward_density)
    s_all, d_all, sig_all, vel_all, pot_all = load_test(args.data, NCELL)
    if args.use_vel and vel_all is None:
        raise SystemExit("--use-vel 1 but data has no v_obs keys; regenerate with --n-gal")
    if args.use_pot and pot_all is None:
        raise SystemExit("--use-pot 1 but data has no pot_obs keys; regenerate with --gen-pot")
    print(f"[vel] use_vel={args.use_vel} (data has v_los: {vel_all is not None}) | "
          f"use_pot={args.use_pot} (data has potential: {pot_all is not None})")
    if args.warm and os.path.exists(args.warm):
        pred = np.load(args.warm)["pred"].astype(np.float64).reshape(-1, NCELL)
        warm_src = "CNN"
    else:
        pred = np.zeros((s_all.shape[0], NCELL))
        warm_src = "zeros"
    o0 = args.obj_start
    o1 = min(o0 + args.nobj, s_all.shape[0])
    obj_idx = list(range(o0, o1))
    Enp = np.asarray(build_basis(N, args.P))
    print(f"[data] {args.data} test={s_all.shape[0]} obj, using {obj_idx}; "
          f"warm={warm_src}; P={args.P}; sigma~{sig_all[o0:o1].mean():.3e}")

    Z_mean, Z_map, accs = [], [], []
    t0 = time.time()
    for o in obj_idx:
        warm_mis = float(jnp.linalg.norm(fwd(jnp.asarray(pred[o])) - jnp.asarray(d_all[o]))
                         / sig_all[o] / np.sqrt(NCELL))
        to = time.time()
        s_map_pre = None
        if args.load_map:
            mp = f"{args.load_map}_obj{o}.npy"
            s_map_pre = np.load(mp); print(f"  [load_map] {mp}", flush=True)
        _sfx = f"_{args.tag}" if args.tag else ""
        map_save_path = (os.path.join(args.out, f"wp2_map_n{N}{_sfx}_obj{o}.npy")
                         if args.save_map else None)
        vel_o = None
        if args.use_vel and vel_all is not None:
            vel_o = dict(gidx=vel_all["gidx"][o], xg=vel_all["xg"][o],
                         v_obs=vel_all["v_obs"][o], sigma_v=vel_all["sigma_v"][o])
        pot_o = None
        if args.use_pot and pot_all is not None:
            pot_o = dict(pot_obs=pot_all["pot_obs"][o], sigma_pot=pot_all["sigma_pot"][o])
        s_map, samp, acc, eps, L = run_object(
            N, forward_density, jnp.asarray(s_all[o]), jnp.asarray(d_all[o]),
            sig_all[o], pred[o], args.P, args.probes, args.warmup, args.samples,
            args.traj, seed=100 + o, s_map_pre=s_map_pre, lbfgs_iters=args.lbfgs_iters,
            pmap_iters=args.pmap_iters, map_save_path=map_save_path,
            map_only=args.map_only, l_cap=args.L_cap, lowk_clamp=args.lowk_clamp,
            forward_full=forward_full, conf=conf, vel=vel_o, pot=pot_o)
        if args.map_only:
            print(f"[obj {o}] map_only: MAP saved, skipping HMC "
                  f"(obj_t={time.time()-to:.0f}s)", flush=True)
            continue
        a_samp = samp @ Enp.T
        hmc_mean, hmc_std = a_samp.mean(0), a_samp.std(0)
        a_true = Enp @ s_all[o]; a_map = Enp @ np.asarray(s_map)
        z_mean = (a_true - hmc_mean) / (hmc_std + 1e-12)
        z_map = (a_true - a_map) / (hmc_std + 1e-12)
        Z_mean.append(z_mean); Z_map.append(z_map); accs.append(acc)
        ess = mode_ess(a_samp)  # effective sample size per low-k mode
        if args.save_trace:
            np.save(os.path.join(args.out, f"wp2_trace_n{N}{_sfx}_obj{o}.npy"),
                    a_samp.astype(np.float32))
        print(f"[obj {o}] warm_mis={warm_mis:.2f} acc={acc:.2f} eps={eps:.3f} L={L} "
              f"|z_mean|={np.abs(z_mean).mean():.2f} |z_map|={np.abs(z_map).mean():.2f} "
              f"ESS={ess.mean():.1f}(min {ess.min():.1f}/{a_samp.shape[0]}) "
              f"peakGPU={peak_gib():.1f}GiB obj_t={time.time()-to:.0f}s "
              f"tot={time.time()-t0:.0f}s", flush=True)
        # per-object checkpoint: crash/wall still leaves completed objects
        # (the refined MAP is already saved inside run_object via map_save_path)
        np.savez(os.path.join(args.out, f"wp2_hybrid_n{N}{_sfx}.npz"),
                 Z_mean=np.array(Z_mean), Z_map=np.array(Z_map),
                 accs=np.array(accs), obj_idx=np.array(obj_idx[:len(Z_mean)]))

    Z_mean, Z_map = np.array(Z_mean), np.array(Z_map)
    print(f"\n[summary N={N}] nobj={len(obj_idx)} mean_acc={np.mean(accs):.2f} "
          f"pooled std(z_mean)={Z_mean.std():.3f} std(z_map)={Z_map.std():.3f} "
          f"PEAK GPU={peak_gib():.1f} GiB", flush=True)
    suffix = f"_{args.tag}" if args.tag else ""
    outp = os.path.join(args.out, f"wp2_hybrid_n{N}{suffix}.npz")
    np.savez(outp, Z_mean=Z_mean, Z_map=Z_map, accs=np.array(accs),
             obj_idx=np.array(obj_idx))
    print(f"[out] saved {outp}")


if __name__ == "__main__":
    main()
