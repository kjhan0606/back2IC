#!/usr/bin/env python
"""CIRCLE WP2 -- multigrid MAP prototype for N=128.

Cold-start L-BFGS on the 2.1M-dim N=128 field stalls (|grad|~5e4, success=False),
which poisons the Gauss-Newton preconditioner and collapses HMC. This script tests
whether a coarse->fine (multigrid) initialization fixes the MAP convergence.

Same physical box (512 Mpc) at two resolutions:
  coarse: N=32, ptcl_spacing=16   (8x fewer cells per dim)
  fine:   N=128, ptcl_spacing=4

Per single test object:
  1) restrict fine observation d_obs(128^3) -> d_c(32^3) by 4^3 block-mean
  2) solve the coarse MAP (cheap) with L-BFGS
  3) prolong s_c(32^3) -> s_init(128^3) by unitary-FFT zero-pad (low-k copied,
     high-k = 0 = prior mean)
  4) refine the fine MAP with L-BFGS from s_init, and -- as a control -- from zeros
  5) report |grad| / success for both, plus low-k r(k) of each MAP vs s_true

Success criterion (honest): the prolonged init must drive fine |grad| far below the
cold-start ~5e4 (ideally <~1e2) for the multigrid path to be worth wiring into HMC.

Run:
  srun -p h200,h100,a100,a40 --gres=gpu:1 -c 8 -t 01:00:00 -J mgmap \
      $CIRCLE_PY -u wp2_mgmap.py --data ./data128 --obj 0 --c_iters 400 --f_iters 400
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"
import glob, time, argparse
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)

HERE = os.path.dirname(os.path.abspath(__file__))


def build_world(N, spacing):
    conf = Configuration(ptcl_spacing=spacing, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                         float_dtype=jnp.float64)
    cosmo = boltzmann(SimpleLCDM(conf), conf)

    def forward_density(s):
        lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
        ptcl, obs = lpt(lin, cosmo, conf)
        ptcl, obs = nbody(ptcl, obs, cosmo, conf)
        return scatter(ptcl, conf).reshape(-1)

    return conf, cosmo, forward_density


def restrict(d_fine, Nf, Nc):
    """Block-mean a fine (Nf^3) field to coarse (Nc^3). Nf must be a multiple of Nc."""
    b = Nf // Nc
    return d_fine.reshape(Nc, b, Nc, b, Nc, b).mean(axis=(1, 3, 5))


def prolong(s_c, Nc, Nf):
    """Unitary-FFT zero-pad a coarse whitened field (Nc^3) to fine (Nf^3): copy the
    coarse Fourier coefficients onto matching k of the fine grid, high-k -> 0.
    Modal amplitudes are preserved (a mode of coeff c at wavevector k stays c)."""
    Sc = np.fft.fftn(s_c.reshape(Nc, Nc, Nc), norm="ortho")
    Sf = np.zeros((Nf, Nf, Nf), dtype=complex)
    h = Nc // 2  # coarse freqs split as [0..h-1] (>=0) and [Nf-h..] (<0)
    for ix, sx in ((slice(0, h), slice(0, h)), (slice(h, Nc), slice(Nf - h, Nf))):
        for iy, sy in ((slice(0, h), slice(0, h)), (slice(h, Nc), slice(Nf - h, Nf))):
            for iz, sz in ((slice(0, h), slice(0, h)), (slice(h, Nc), slice(Nf - h, Nf))):
                Sf[sx, sy, sz] = Sc[ix, iy, iz]
    s_f = np.fft.ifftn(Sf, norm="ortho").real
    return s_f.reshape(-1)


def lowk_rk(s_true, s_pred, N, box, nbin=8):
    """Cross-correlation r(k) of two real fields, low-k bins only."""
    dx = box / N
    kf = 2 * np.pi / box
    k1 = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    kk = np.sqrt(KX**2 + KY**2 + KZ**2)
    A = np.fft.fftn(s_true.reshape(N, N, N))
    B = np.fft.fftn(s_pred.reshape(N, N, N))
    bins = (np.arange(1, nbin + 1) + 0.5) * kf
    kc, rk = [], []
    lo = 0.5 * kf
    for hi in bins:
        m = (kk >= lo) & (kk < hi)
        if m.sum() > 0:
            cross = np.real(A[m] * np.conj(B[m])).sum()
            pa = (np.abs(A[m])**2).sum(); pb = (np.abs(B[m])**2).sum()
            rk.append(cross / np.sqrt(pa * pb + 1e-30)); kc.append(0.5 * (lo + hi))
        lo = hi
    return np.array(kc), np.array(rk)


def seed_noise(n, amp, rng):
    """L-BFGS must NOT start at exactly s=0: zero displacement -> uniform PM density
    -> degenerate point where reverse-mode AD gives a ~zero-descent gradient and the
    line search fails (nit=0). A tiny random seed escapes it."""
    return amp * rng.standard_normal(n)


def map_solve(forward_density, d_obs, sig2, s0, maxiter, label):
    def neg_log_post(s):
        d = forward_density(s)
        return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)
    val_grad = jax.jit(jax.value_and_grad(neg_log_post))

    def fg(x):
        v, g = val_grad(jnp.asarray(x)); return float(v), np.asarray(g, np.float64)
    t = time.time()
    res = minimize(fg, np.asarray(s0, np.float64), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8})
    gnorm = float(np.linalg.norm(res.jac))
    print(f"    [{label}] nit={res.nit} fun={res.fun:.4e} |grad|={gnorm:.4e} "
          f"success={res.success} ({time.time()-t:.0f}s)", flush=True)
    return np.asarray(res.x), gnorm


def load_obj(data_dir, NCELL, o):
    f = sorted(glob.glob(os.path.join(data_dir, "test", "shard_*.npz")))[0]
    z = np.load(f)
    return (z["s"][o].astype(np.float64).reshape(-1),
            z["d_obs"][o].astype(np.float64).reshape(-1),
            float(z["sigma"][o]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data128")
    ap.add_argument("--Nf", type=int, default=128)
    ap.add_argument("--Nc", type=int, default=32)
    ap.add_argument("--spacing", type=float, default=4.0)
    ap.add_argument("--obj", type=int, default=0)
    ap.add_argument("--c_iters", type=int, default=400)
    ap.add_argument("--f_iters", type=int, default=400)
    ap.add_argument("--seed_amp", type=float, default=0.1,
                    help="amplitude of the random L-BFGS seed (must be >0; s=0 is degenerate)")
    ap.add_argument("--skip_ctrl", action="store_true",
                    help="skip the noisy-seed control refine (saves time)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    Nf, Nc = args.Nf, args.Nc
    box = Nf * args.spacing
    sp_c = args.spacing * (Nf // Nc)
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]}")
    print(f"[grid] fine {Nf}^3 sp={args.spacing} | coarse {Nc}^3 sp={sp_c} | "
          f"box={box:.0f} Mpc | obj={args.obj}")

    s_true, d_obs, sigma = load_obj(args.data, Nf**3, args.obj)
    sig2_f = sigma**2
    # do NOT shrink sig_c: the coarse-vs-fine PM model mismatch dominates the averaged
    # noise, so a tight data weight only stiffens an inconsistent fit (-> nit=0).
    sig2_c = sigma**2
    d_c = restrict(d_obs, Nf, Nc).reshape(-1)
    print(f"[obj] sigma={sigma:.4e}; d_obs range [{d_obs.min():.2f},{d_obs.max():.2f}] "
          f"d_c range [{d_c.min():.2f},{d_c.max():.2f}]", flush=True)

    # --- coarse MAP (noisy seed; s=0 is degenerate) ---
    _, _, fwd_c = build_world(Nc, sp_c)
    s_c, g_c = map_solve(fwd_c, jnp.asarray(d_c), sig2_c,
                         seed_noise(Nc**3, args.seed_amp, rng), args.c_iters, "coarse")
    kc_c, rk_c = lowk_rk(restrict(s_true, Nf, Nc).reshape(-1), s_c, Nc, box, nbin=6)
    print(f"    [coarse r(k)] " + " ".join(f"{r:.3f}" for r in rk_c), flush=True)

    # --- prolong & fine refine ---
    # prolonged field has high-k = 0; add small high-k noise so the fine start is not
    # itself near the degenerate uniform point.
    s_init = prolong(s_c, Nc, Nf) + seed_noise(Nf**3, 0.05 * args.seed_amp, rng)
    _, _, fwd_f = build_world(Nf, args.spacing)
    print(f"[prolong] s_init std={s_init.std():.4f}; fwd mismatch_init="
          f"{float(jnp.linalg.norm(fwd_f(jnp.asarray(s_init))-jnp.asarray(d_obs))/sigma/np.sqrt(Nf**3)):.3f}",
          flush=True)
    s_map_mg, g_mg = map_solve(fwd_f, jnp.asarray(d_obs), sig2_f,
                               s_init, args.f_iters, "fine<-mg")
    kc, rk_mg = lowk_rk(s_true, s_map_mg, Nf, box)
    print(f"    [fine<-mg r(k)] " + " ".join(f"{r:.3f}" for r in rk_mg), flush=True)

    # --- control: fine from a pure noisy seed (is multigrid even necessary?) ---
    if not args.skip_ctrl:
        s_map_ns, g_ns = map_solve(fwd_f, jnp.asarray(d_obs), sig2_f,
                                   seed_noise(Nf**3, args.seed_amp, rng),
                                   args.f_iters, "fine<-noise")
        _, rk_ns = lowk_rk(s_true, s_map_ns, Nf, box)
        print(f"    [fine<-noise r(k)] " + " ".join(f"{r:.3f}" for r in rk_ns),
              flush=True)
    else:
        g_ns, rk_ns = float("nan"), None

    print(f"\n[verdict obj {args.obj}] coarse|grad|={g_c:.3e}  "
          f"fine<-mg|grad|={g_mg:.3e}  fine<-noise|grad|={g_ns:.3e}")
    msg = f"  low-k r(k): mg={rk_mg[0]:.3f}"
    if rk_ns is not None:
        msg += f"  noise={rk_ns[0]:.3f}"
    print(msg)
    out = os.path.join(HERE, f"wp2_mgmap_obj{args.obj}.npz")
    np.savez(out, s_c=s_c, s_map_mg=s_map_mg, g_c=g_c, g_mg=g_mg, g_ns=g_ns,
             kc=kc, rk_mg=rk_mg, rk_ns=rk_ns if rk_ns is not None else [])
    print(f"[out] saved {out}")


if __name__ == "__main__":
    main()
