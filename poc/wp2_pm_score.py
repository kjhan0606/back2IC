#!/usr/bin/env python
"""CIRCLE WP2 -- pmwd forward-model (PM) score of the trained amortized score net.

Calibration std(z) only measures IC-space posterior SPREAD. The real grade is
posterior-predictive: take the score net's IC reconstruction s_hat, run it FORWARD
through pmwd to a=1, and ask how well the predicted final density reproduces d_obs.

Data gen: d_obs = g(s_true) + sigma * eps  (sigma = per-object noise = sig_all[o]).
So the NOISE FLOOR is  chi2/dof = ||g(s_true) - d_obs||^2 / (sigma^2 * NCELL) ~ 1.0.
A perfect reconstruction reaches the floor; under-fit reconstructions sit above it.
Reference (memory): annealed Langevin sits ~10-12x the floor at N=128 (slightly under-fit).

For each test object we report, for the posterior MEAN reconstruction s_mean and for
individual posterior samples:
  chi2/dof (vs noise floor)         -- forward-model misfit grade
  r_final  = corr(g(s_hat), d_obs)  -- final-field cross-correlation
  r_clean  = corr(g(s_hat), g(s_true))  -- fidelity to the noiseless truth-forward
  r_IC     = corr(s_hat, s_true)    -- IC-space phase recovery (large scales)
s_mean fields are saved so no re-sampling is needed for follow-up analysis.

Run (one GPU):
  sbatch -p h200,h100,a100 --gres=gpu:1 -t 02:00:00 --wrap \
   "$PY -u wp2_pm_score.py --N 128 --data data128 --ckpt score_n128_e1_snap.eqx \
        --nobj 12 --n_samples 8 --fwd_samples 4 --batch 4 --tag e1 --out data128"
"""
import os, argparse, pickle
import numpy as np
from scipy.ndimage import uniform_filter      # real-space box (top-hat) smoothing
import jax, jax.numpy as jnp
import equinox as eqx

# importing wp2_hybrid_scalable enables x64 (pmwd needs it); keep the NN in float32.
from wp2_hybrid_scalable import build_world, load_test
from wp2_score import UNet3D, make_schedule
jax.config.update("jax_enable_x64", True)   # pmwd forward in float64


def corr(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def scale_rk(d1, d2, box, nbin=3):
    """Scale-dependent cross-correlation r(k) and transfer T(k)=sqrt(P2/P1)
    between two density cubes, in `nbin` log-k bands (low/mid/high). Pixel-by-pixel
    full-res comparison is dominated by irrecoverable small scales; this resolves
    WHERE the reconstruction matches. delta = d/mean(d)-1 to compare structure."""
    n = d1.shape[0]; dx = box / n
    a = (d1 / d1.mean() - 1.0); b = (d2 / d2.mean() - 1.0)
    ka = np.fft.rfftn(a); kb = np.fft.rfftn(b)
    kx = 2 * np.pi * np.fft.fftfreq(n, d=dx); kz = 2 * np.pi * np.fft.rfftfreq(n, d=dx)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kk = np.sqrt(KX**2 + KY**2 + KZ**2).ravel()
    P1 = (np.abs(ka)**2).ravel(); P2 = (np.abs(kb)**2).ravel()
    Px = np.real(ka * np.conj(kb)).ravel()
    m = kk > 0
    kny = np.pi / dx
    edges = np.logspace(np.log10(2*np.pi/box), np.log10(kny), nbin + 1)
    out = []
    for i in range(nbin):
        sel = m & (kk >= edges[i]) & (kk < edges[i+1])
        if sel.sum() < 1:
            out.append((float(edges[i]), float(edges[i+1]), float("nan"), float("nan")))
            continue
        r = Px[sel].sum() / (np.sqrt(P1[sel].sum() * P2[sel].sum()) + 1e-30)
        T = np.sqrt(P2[sel].sum() / (P1[sel].sum() + 1e-30))
        out.append((float(edges[i]), float(edges[i+1]), float(r), float(T)))
    return out


def load_model(ckpt):
    with open(ckpt, "rb") as fh:
        meta = pickle.load(fh)
        model = UNet3D(C=meta["C"], key=jax.random.PRNGKey(0))
        model = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if eqx.is_array(x)
            and jnp.issubdtype(x.dtype, jnp.floating) else x, model)
        model = eqx.tree_deserialise_leaves(fh, model)
    return model, meta


def smooth_xcorr(d1, d2, scales_cells):
    """Real-space cross-correlation of two density cubes after BOX (top-hat)
    smoothing at multiple scales. delta=d/mean-1; periodic (mode='wrap') box of
    side R cells. Large R keeps only large scales -> r->1 if large scales agree;
    R=1 (no smoothing) = full pixel-by-pixel. Complementary to Fourier r(k)."""
    a = d1 / d1.mean() - 1.0; b = d2 / d2.mean() - 1.0
    out = []
    for R in scales_cells:
        if R <= 1:
            sa, sb = a, b
        else:
            sa = uniform_filter(a, size=int(R), mode="wrap")
            sb = uniform_filter(b, size=int(R), mode="wrap")
        out.append(corr(sa, sb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--data", default="data128")
    ap.add_argument("--ckpt", required=True)          # comma-separated list -> ensemble of s_mean
    ap.add_argument("--nobj", type=int, default=12)
    ap.add_argument("--obj_start", type=int, default=0)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--fwd_samples", type=int, default=4)   # how many individual samples to forward
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tag", default="e1")
    ap.add_argument("--out", default="data128")
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} box={N*4.0:.0f} Mpc", flush=True)

    ckpts = args.ckpt.split(",")
    models, metas = [], []
    for c in ckpts:
        m, mt = load_model(c); models.append(m); metas.append(mt)
    T = metas[0]["T"]
    betas, alphas, abars = make_schedule(T)
    print(f"[ckpts] {ckpts} T={T}", flush=True)

    conf, cosmo, forward_density, _ = build_world(N)
    fwd = jax.jit(forward_density)

    s_all, d_all, sig_all, _, _ = load_test(args.data, NCELL)
    o0, o1 = args.obj_start, min(args.obj_start + args.nobj, s_all.shape[0])
    obj_idx = list(range(o0, o1))
    print(f"[score] objs {obj_idx} n_samples={args.n_samples} fwd_samples={args.fwd_samples}", flush=True)

    @eqx.filter_jit
    def ddpm_step(model, S, d, t_idx, key):
        eps = jax.vmap(lambda s: model(s, d, t_idx.astype(jnp.float32) / T))(S)
        ab = abars[t_idx]; a = alphas[t_idx]; b = betas[t_idx]
        mean = (S - b / jnp.sqrt(1.0 - ab) * eps) / jnp.sqrt(a)
        z = jax.random.normal(key, S.shape, dtype=jnp.float32)
        return mean + jnp.where(t_idx > 0, jnp.sqrt(b), 0.0) * z

    def sample_member(model, dmu, dsd, d_obs_cube, o):
        d = jnp.asarray((d_obs_cube.astype(np.float32) - dmu) / dsd)
        key = jax.random.PRNGKey(1000 + o)
        outs = []; done = 0
        while done < args.n_samples:
            b = min(args.batch, args.n_samples - done)
            key, k0 = jax.random.split(key)
            S = jax.random.normal(k0, (b, N, N, N), dtype=jnp.float32)
            for t in range(T - 1, -1, -1):
                key, kt = jax.random.split(key)
                S = ddpm_step(model, S, d, jnp.array(t), kt)
            outs.append(np.asarray(S).reshape(b, -1)); done += b
        return np.concatenate(outs, 0)   # (n_samples, NCELL) float32

    SCALES = [1, 2, 4, 8, 16, 32]            # box-smoothing side in cells (x4 Mpc)
    rows = []; s_mean_save = []; dclean_save = []; dmean_save = []; sxc_save = []
    for o in obj_idx:
        d_obs = d_all[o]                         # float64 (NCELL,)
        sig2 = float(sig_all[o]) ** 2
        dcube = d_obs.reshape(N, N, N)

        # noise floor from the true IC forward
        d_clean = np.asarray(fwd(jnp.asarray(s_all[o])))
        chi2_floor = float(np.sum((d_clean - d_obs) ** 2) / (sig2 * NCELL))

        # posterior samples (pooled across members for the ensemble s_mean)
        Spool = np.concatenate([
            sample_member(models[mi], metas[mi]["dmu"], metas[mi]["dsd"], dcube, o)
            for mi in range(len(models))], 0)            # (M*n_samples, NCELL)
        s_mean = Spool.mean(0)                            # posterior mean reconstruction

        # forward the posterior mean
        d_mean = np.asarray(fwd(jnp.asarray(s_mean, jnp.float64)))
        chi2_mean = float(np.sum((d_mean - d_obs) ** 2) / (sig2 * NCELL))
        r_final = corr(d_mean, d_obs)
        r_clean = corr(d_mean, d_clean)
        r_IC = corr(s_mean, s_all[o])

        # forward a few individual samples -> <chi2> (per-sample misfit, no mean-smoothing)
        nf = min(args.fwd_samples, Spool.shape[0])
        chi2_s = []
        for j in range(nf):
            dj = np.asarray(fwd(jnp.asarray(Spool[j], jnp.float64)))
            chi2_s.append(float(np.sum((dj - d_obs) ** 2) / (sig2 * NCELL)))
        chi2_samp = float(np.mean(chi2_s))

        # pixel-by-pixel: relative RMS of the two PMWD current-density fields, and r(k)
        rel_rms = float(np.sqrt(np.mean((d_mean - d_clean) ** 2)) / (d_clean.std() + 1e-30))
        rk = scale_rk(d_clean.reshape(N, N, N), d_mean.reshape(N, N, N), N * 4.0, nbin=3)
        rk_lo, rk_mid, rk_hi = rk[0][2], rk[1][2], rk[2][2]

        # real-space cross-correlation vs box-smoothing scale: PMWD(s_true) vs PMWD(s_hat)
        sxc = smooth_xcorr(d_clean.reshape(N, N, N), d_mean.reshape(N, N, N), SCALES)

        rows.append((o, chi2_floor, chi2_mean, chi2_samp, r_final, r_clean, r_IC,
                     rel_rms, rk_lo, rk_mid, rk_hi))
        s_mean_save.append(s_mean.astype(np.float32))
        dclean_save.append(d_clean.astype(np.float32))
        dmean_save.append(d_mean.astype(np.float32))
        sxc_save.append(sxc)
        print(f"[obj {o:2d}] floor={chi2_floor:6.2f}  chi2_mean={chi2_mean:8.2f} "
              f"(={chi2_mean/chi2_floor:5.1f}x floor)  <chi2_samp>={chi2_samp:8.2f}  "
              f"r_final={r_final:.3f} r_clean={r_clean:.3f} r_IC={r_IC:.3f}  "
              f"relRMS={rel_rms:.2f}  r(k)[lo/mid/hi]={rk_lo:.2f}/{rk_mid:.2f}/{rk_hi:.2f}\n"
              f"          box-smooth x-corr @[{','.join(str(s) for s in SCALES)}]cells(x4Mpc): "
              f"{'/'.join(f'{v:.2f}' for v in sxc)}", flush=True)
        np.savez(os.path.join(args.out, f"wp2_pmscore_n{N}_{args.tag}.npz"),
                 rows=np.array(rows, dtype=np.float64),
                 cols=np.array(["obj", "chi2_floor", "chi2_mean", "chi2_samp",
                                "r_final", "r_clean", "r_IC",
                                "rel_rms", "rk_lo", "rk_mid", "rk_hi"]),
                 obj_idx=np.array([r[0] for r in rows]),
                 s_mean=np.array(s_mean_save),
                 d_clean=np.array(dclean_save), d_mean=np.array(dmean_save),
                 smooth_scales=np.array(SCALES), smooth_xcorr=np.array(sxc_save))

    R = np.array([r[1:] for r in rows])
    fl, cm, cs, rf, rc, ric, rr, rlo, rmid, rhi = R.mean(0)
    sxc_mean = np.array(sxc_save).mean(0)
    print("\n=== PM SCORE SUMMARY (%d obj, tag=%s) ===" % (len(rows), args.tag))
    print(f" noise floor chi2/dof      : {fl:7.2f}  (ideal ~1.0)")
    print(f" posterior-MEAN  chi2/dof  : {cm:7.2f}  = {cm/fl:5.1f}x floor")
    print(f" posterior-SAMPLE <chi2>   : {cs:7.2f}  = {cs/fl:5.1f}x floor")
    print(f" r_final (g(s_hat),d_obs)  : {rf:.3f}   [global pixel-by-pixel]")
    print(f" r_clean (g(s_hat),g(s_t)) : {rc:.3f}   [global pixel-by-pixel, noiseless]")
    print(f" r_IC    (s_hat,s_true)    : {ric:.3f}")
    print(f" pixel rel-RMS |D2-D1|/sd  : {rr:.3f}")
    print(f" r(k) low / mid / high     : {rlo:.3f} / {rmid:.3f} / {rhi:.3f}   "
          f"[Fourier scale-resolved; low-k = recoverable]")
    print(" box-smooth x-corr  D1=PMWD(s_true) vs D2=PMWD(s_hat):")
    for sc, v in zip(SCALES, sxc_mean):
        print(f"   R={sc:3d} cells ({sc*4:4d} Mpc) : r = {v:.3f}")
    print(" reference: anneal ~10-12x floor at N=128 (memory project_diffusion_verdict)")


if __name__ == "__main__":
    main()
