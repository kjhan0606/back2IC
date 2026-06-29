#!/usr/bin/env python
"""CIRCLE WP2 -- one full hybrid round at N=32 (warm-start -> HMC posterior).

This closes the N=32 validation loop. The amortized CNN (wp2_train_cnn.py) gives a
posterior-MEAN warm-start s^(0)=g(d_obs). Here we add the explicit refinement on top
of it for several reserved-test objects, running preconditioned HMC against the exact
differentiable pmwd forward and the analytic Gaussian prior score (grad log prior = -s).
The output we report is the posterior MEAN and per-mode standard deviation, not a MAP
point estimate, and we check calibration with standardized residuals z=(truth-mean)/std
on a low-k mode basis (an SBC-style coverage check).

Scalability note. The 16^3 PoC used a DENSE Gauss-Newton Hessian as the HMC mass
matrix. At 32^3 (32768 parameters) a dense Hessian is 8.6 GB and its Cholesky is
infeasible, so we use a DIAGONAL mass matrix instead, estimated matrix-free with a
few Hutchinson probes of the Gauss-Newton Hessian diagonal,
    diag(J^T J)_i = E_z[ z_i (J^T J z)_i ],   z ~ Rademacher,
where J z is a forward-mode jvp and J^T y is a reverse-mode vjp of the forward model.
No N x N matrix is ever formed.

Run (a10):
  srun -p a10 --gres=gpu:1 -c 8 -t 02:00:00 -J hybn32 \
       $PY -u wp2_hybrid_n32.py --nobj 6 --samples 120 --warmup 40
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"

import glob, time, argparse
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)

N = 32
NCELL = N**3
HERE = os.path.dirname(os.path.abspath(__file__))

conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def forward_density(s):
    lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
    ptcl, obs = lpt(lin, cosmo, conf)
    ptcl, obs = nbody(ptcl, obs, cosmo, conf)
    return scatter(ptcl, conf).reshape(-1)


fwd = jax.jit(forward_density)


def build_basis(P):
    """Lowest-P real Fourier modes (k ascending), orthonormalized."""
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


def load_test():
    f = sorted(glob.glob(os.path.join(HERE, "data", "test", "shard_*.npz")))[0]
    z = np.load(f)
    return (z["s"].astype(np.float64).reshape(-1, NCELL),
            z["d_obs"].astype(np.float64).reshape(-1, NCELL),
            z["sigma"].astype(np.float64))


def _F(x):                          # unitary forward FFT on the cube
    return jnp.fft.fftn(x.reshape(N, N, N), norm="ortho")


def _Fi(xk):                        # unitary inverse FFT, real part, flattened
    return jnp.fft.ifftn(xk, norm="ortho").real.reshape(-1)


def apply_kdiag(D, p):
    """Real-symmetric PSD operator  Phi^{-1} D Phi  for a real Fourier-diagonal D."""
    return _Fi(D * _F(p))


def fourier_mass(s0, sig2, n_probe, seed):
    """Fourier-diagonal of the Gauss-Newton mass  M(k) = (J^T J)(k,k)/sig2 + 1.

    The real-space diagonal of J^T J is ~uniform for a translation-quasi-invariant
    forward map, hence useless as a preconditioner. In Fourier space J^T J is nearly
    diagonal, and the unitary-FFT identity
        (J^T J)(k,k) = E_z[ |Phi(J^T z)(k)|^2 ],   z ~ N(0,I) in data space,
    gives it with vjp's only (pmwd forbids forward-mode). The prior precision is the
    identity in whitened coordinates, so it adds 1 per mode.
    """
    rng = np.random.default_rng(seed)
    _, vjp_fn = jax.vjp(forward_density, s0)
    acc = jnp.zeros((N, N, N))
    for _ in range(n_probe):
        z = jnp.asarray(rng.standard_normal(NCELL), dtype=jnp.float64)
        Jtz = vjp_fn(z)[0]
        acc = acc + jnp.abs(_F(Jtz)) ** 2
    return acc / n_probe / sig2 + 1.0          # M(k): GN Fourier-diag / sig2 + prior


def run_object(s_true, d_obs, sigma, s_warm, P, n_probe, warmup, samples,
               traj, seed):
    sig2 = float(sigma**2)

    def neg_log_post(s):
        d = forward_density(s)
        return 0.5 / sig2 * jnp.sum((d - d_obs) ** 2) + 0.5 * jnp.sum(s ** 2)

    grad_nlp = jax.jit(jax.grad(neg_log_post))
    val_grad = jax.jit(jax.value_and_grad(neg_log_post))
    U = lambda x: float(neg_log_post(x))

    # MAP from warm-start (cheap reference; L-BFGS scales fine)
    def fg(x):
        v, g = val_grad(jnp.asarray(x)); return float(v), np.asarray(g, np.float64)
    s_map = jnp.asarray(minimize(fg, np.asarray(s_warm, np.float64), jac=True,
                                 method="L-BFGS-B",
                                 options={"maxiter": 150, "ftol": 1e-11,
                                          "gtol": 1e-9}).x)

    M = fourier_mass(s_map, sig2, n_probe, seed)       # Fourier-diagonal mass M(k)
    Dinv = 1.0 / M; Dhalf = jnp.sqrt(M)
    Minv = jax.jit(lambda p: apply_kdiag(Dinv, p))     # M^{-1} p
    Mhalf = jax.jit(lambda z: apply_kdiag(Dhalf, z))   # M^{1/2} z (momentum draw)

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

    rng = np.random.default_rng(seed + 1)
    eps0 = find_eps(s_map, rng)
    L = int(max(4, round(traj / eps0)))               # warmup trajectory length

    # dual-averaging step-size adaptation over warmup (Hoffman & Gelman 2014)
    mu = np.log(10 * eps0); logeps = np.log(eps0); logeps_bar = 0.0
    Hbar = 0.0; gamma = 0.05; t0 = 10.0; kappa = 0.75; target = 0.7

    s = jnp.asarray(s_map); n_acc = 0; sm = []         # seed in the bulk (MAP)
    u0 = U(s)
    for t in range(warmup + samples):
        if t == warmup:                               # lock eps, lengthen trajectory
            eps = float(np.exp(logeps_bar))
            L = int(max(4, round(traj / eps)))
        eps = np.exp(logeps) if t < warmup else eps
        p = Mhalf(jnp.asarray(rng.standard_normal(NCELL)))
        H0 = U(s) + kinetic(p)
        s_new, p_new = leapfrog(s, p, eps, L)
        Hn = U(s_new) + kinetic(p_new)
        dH = H0 - Hn
        alpha = 0.0 if not np.isfinite(Hn) else float(min(1.0, np.exp(min(0.0, dH))))
        if np.isfinite(Hn) and np.log(rng.uniform()) < dH:
            s = s_new
            if t >= warmup:
                n_acc += 1
        if t < warmup:                                # adapt eps toward target accept
            m = t + 1.0
            Hbar = (1 - 1 / (m + t0)) * Hbar + (target - alpha) / (m + t0)
            logeps = mu - np.sqrt(m) / gamma * Hbar
            eta = m ** (-kappa)
            logeps_bar = eta * logeps + (1 - eta) * logeps_bar
        else:
            sm.append(np.asarray(s))
    samp = np.stack(sm)
    acc = n_acc / samples
    return s_map, samp, acc, eps, L, u0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nobj", type=int, default=6, help="number of test objects")
    ap.add_argument("--P", type=int, default=12, help="low-k basis modes for z-scores")
    ap.add_argument("--probes", type=int, default=8, help="Hutchinson probes for diag mass")
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--samples", type=int, default=120)
    ap.add_argument("--traj", type=float, default=2.0)
    args = ap.parse_args()
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3")

    s_all, d_all, sig_all = load_test()
    pred = np.load(os.path.join(HERE, "wp2_cnn_pred.npz"))["pred"]
    pred = pred.astype(np.float64).reshape(-1, NCELL)
    nobj = min(args.nobj, s_all.shape[0])
    E = build_basis(args.P)
    Enp = np.asarray(E)
    print(f"[data] test={s_all.shape[0]} objects, using {nobj}; "
          f"P={args.P} low-k modes; sigma~{sig_all[:nobj].mean():.3e}")

    Z_map, Z_mean, accs = [], [], []
    t0 = time.time()
    for o in range(nobj):
        s_true = jnp.asarray(s_all[o]); d_obs = jnp.asarray(d_all[o])
        s_warm = pred[o]
        warm_mis = float(jnp.linalg.norm(fwd(jnp.asarray(s_warm)) - d_obs)
                         / sig_all[o] / np.sqrt(NCELL))
        s_map, samp, acc, eps, L, u0 = run_object(
            s_true, d_obs, sig_all[o], s_warm, args.P, args.probes,
            args.warmup, args.samples, args.traj, seed=100 + o)
        a_samp = samp @ Enp.T
        hmc_mean = a_samp.mean(0); hmc_std = a_samp.std(0)
        a_true = Enp @ np.asarray(s_all[o]); a_map = Enp @ np.asarray(s_map)
        # MAP width from same diagonal mass (Laplace proxy on basis)
        z_mean = (a_true - hmc_mean) / (hmc_std + 1e-12)
        # map residual normalized by HMC std (shows MAP bias on stiff modes)
        z_map = (a_true - a_map) / (hmc_std + 1e-12)
        Z_mean.append(z_mean); Z_map.append(z_map); accs.append(acc)
        print(f"[obj {o}] warm_mis={warm_mis:.2f} acc={acc:.2f} eps={eps:.3f} L={L} "
              f"|z_mean|={np.abs(z_mean).mean():.2f} |z_map|={np.abs(z_map).mean():.2f} "
              f"({time.time()-t0:.0f}s)")

    Z_mean = np.array(Z_mean); Z_map = np.array(Z_map)
    print("\n================ N=32 hybrid calibration ================")
    print(f"objects={nobj} modes={args.P} mean_accept={np.mean(accs):.2f}")
    print(f"[posterior MEAN output] z=(truth-mean)/std over all obj x modes:")
    print(f"   mean(z)={Z_mean.mean():+.3f} std(z)={Z_mean.std():.3f} "
          f"(target N(0,1)); |z|<1: {np.mean(np.abs(Z_mean)<1)*100:.0f}% "
          f"|z|<2: {np.mean(np.abs(Z_mean)<2)*100:.0f}% (target 68/95)")
    print(f"[MAP point output]      |z_map| over stiff modes: "
          f"mean={np.abs(Z_map).mean():.2f} max={np.abs(Z_map).max():.2f} "
          f"(MAP biased on stiff modes)")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(-4, 4, 25)
    ax[0].hist(Z_mean.ravel(), bins=bins, density=True, color="C0", alpha=0.6,
               label="HMC posterior-mean z")
    xx = np.linspace(-4, 4, 200)
    ax[0].plot(xx, np.exp(-xx**2/2)/np.sqrt(2*np.pi), "k--", label="N(0,1)")
    ax[0].set_title(f"N=32 hybrid calibration (n={nobj} obj, P={args.P})")
    ax[0].set_xlabel("standardized residual z"); ax[0].legend(fontsize=8)
    ax[1].bar(np.arange(args.P) - 0.2, np.abs(Z_map).mean(0), 0.4, color="C1",
              label="MAP output")
    ax[1].bar(np.arange(args.P) + 0.2, np.abs(Z_mean).mean(0), 0.4, color="C0",
              label="posterior-mean output")
    ax[1].axhline(1, ls=":", c="k"); ax[1].axhline(2, ls="--", c="C3")
    ax[1].set_xlabel("mode (k ascending)"); ax[1].set_ylabel("mean |z|")
    ax[1].set_title("MAP vs posterior-mean per mode"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "wp2_hybrid_n32.png")
    fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")
    np.savez(os.path.join(HERE, "wp2_hybrid_n32.npz"),
             Z_mean=Z_mean, Z_map=Z_map, accs=np.array(accs))
    print("[out] saved wp2_hybrid_n32.npz")


if __name__ == "__main__":
    main()
