#!/usr/bin/env python
"""CIRCLE WP2 -- simulation-based training/validation data generator.

Generates paired (initial whitened field s, observed late-time matter density
d_obs) with the SAME differentiable pmwd forward model used at inference, so the
data generator and the inference likelihood share one implementation -- the
principle established in the PoC (main.tex, sec:wp2data).

  s ~ N(0, I)                          whitened initial field (the inference parameter)
  initial matter density = linear_modes(s)         (deterministic linear transform of s)
  d_clean = F(s) = scatter(nbody(lpt(linear_modes(s))))     observed (late-time) density
  d_obs   = d_clean + sigma * eps,   sigma = noise_frac * std(d_clean)

The pre-trained network's task is the inverse map  d_obs -> s  (== initial density).

Output: sharded .npz (zarr/h5py unavailable in this env). One .npz per shard:
  s      (n, N, N, N) float32   target (initial field)
  d_obs  (n, N, N, N) float32   network input (observed density)
  sigma  (n,)         float32   per-sample noise level
  seed   (n,)         int64     reproducibility
  [d_clean / init_density optional]
plus one meta.json per split.

Embarrassingly parallel over DISJOINT seed ranges: launch one process per seed
range on its own GPU. Keep seed namespaces disjoint across splits to avoid leakage,
e.g.  train: 0..,  val: 1_000_000..,  calib: 2_000_000..,  test: 3_000_000.. .

Examples
--------
# one 64^3 shard of 128 training samples
python wp2_gen_data.py --N 64 --n 128 --seed-start 0 --split train --out ./data

# validation split on a disjoint seed range
python wp2_gen_data.py --N 64 --n 2000 --seed-start 1000000 --split val --out ./data

# Slurm shard (each task a different seed window):
#   srun -p a10 --gres=gpu:1 python wp2_gen_data.py --N 128 --n 1000 \
#        --seed-start $((SLURM_PROCID*1000)) --shard-size 64 --split train --out /scratch/circle
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse
import json
import time
import numpy as np
import jax
import jax.numpy as jnp
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, linear_power, lpt, nbody, scatter)
from circle_los import select_galaxies, predict_vlos, velocity_potential


def make_forward(N, dtype):
    """Return jitted forward F(s)->density and initial_density(s), matching the PoC."""
    conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,) * 3, mesh_shape=1,
                         float_dtype=dtype)
    cosmo = boltzmann(SimpleLCDM(conf), conf)

    def initial_density(s):
        return linear_modes(s.reshape(N, N, N), cosmo, conf, real=True)

    def forward(s):
        lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
        ptcl, obs = lpt(lin, cosmo, conf)
        ptcl, obs = nbody(ptcl, obs, cosmo, conf)
        return scatter(ptcl, conf), ptcl   # density + particles (for v_los sampling)

    return conf, cosmo, jax.jit(forward), jax.jit(initial_density)


def verify_pk(initial_density, conf, cosmo, N, n_real, outdir, seed0=9_000_000):
    """Check that generated initial fields are Gaussian random with the cosmology's P(k).

    Estimator (convention verified empirically, median ratio 1.0 vs pmwd.linear_power):
        delta(x) = linear_modes(s, real=True)         real-space initial overdensity
        delta(k) = cell_vol * rfftn(delta)            discrete -> continuous FT
        P_meas(k) = |delta(k)|^2 / box_vol            binned in |k| shells
    averaged over n_real realizations, compared against pmwd.linear_power(k).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cell_vol = float(conf.cell_vol)
    V = float(conf.box_vol)
    dx = float(conf.cell_size)
    kx = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    kz = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    kf = 2 * np.pi / (N * dx)          # fundamental mode
    kny = np.pi / dx                   # Nyquist
    bins = np.arange(0.5 * kf, kny, kf)

    print(f"[verify] {n_real} realizations at {N}^3, box={N*dx:.0f}, "
          f"k in [{kf:.3f}, {kny:.3f}] ...")
    Psum = np.zeros(kk.shape)
    delta0 = None
    for i in range(n_real):
        s = jax.random.normal(jax.random.PRNGKey(seed0 + i), (N ** 3,))
        delta = np.asarray(initial_density(s))
        if delta0 is None:
            delta0 = delta
        dk = np.fft.rfftn(delta) * cell_vol
        Psum += (np.abs(dk) ** 2) / V
    Pmean = Psum / n_real

    m = kk > 0
    idx = np.digitize(kk[m], bins)
    kc, pm, pt, nm = [], [], [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() < 1:
            continue
        kcen = float(kk[m][sel].mean())
        kc.append(kcen)
        pm.append(float(Pmean[m][sel].mean()))
        pt.append(float(linear_power(jnp.asarray(kcen), None, cosmo, conf)))
        nm.append(int(sel.sum()))
    kc, pm, pt, nm = map(np.asarray, (kc, pm, pt, nm))
    ratio = pm / pt

    # Gaussianity of the real-space field (it is Gaussian by construction)
    x = delta0.ravel()
    xs = (x - x.mean()) / x.std()
    skew = float((xs ** 3).mean())
    exkurt = float((xs ** 4).mean() - 3.0)

    print(f"{'k':>8} {'P_meas':>12} {'P_lin':>12} {'ratio':>7} {'Nmodes':>7}")
    for i in range(len(kc)):
        print(f"{kc[i]:8.4f} {pm[i]:12.4e} {pt[i]:12.4e} {ratio[i]:7.3f} {nm[i]:7d}")
    # modes-weighted median ratio (downweights noisy low-k bins)
    med = float(np.median(ratio))
    wmean = float(np.average(ratio, weights=nm))
    print(f"[verify] P(k) ratio: median={med:.3f}, modes-weighted mean={wmean:.3f} "
          f"(expect ~1.0; per-bin scatter is cosmic variance)")
    print(f"[verify] Gaussianity of initial field: skew={skew:+.3f}, "
          f"excess kurtosis={exkurt:+.3f} (expect ~0)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(kc, pt, "k-", lw=2, label="theory: pmwd linear_power")
    ax[0].loglog(kc, pm, "o", ms=5, color="C0", label=f"measured (avg of {n_real})")
    ax[0].axvline(kny, ls=":", c="C3", lw=1, label="Nyquist")
    ax[0].set_xlabel("k [1/L]"); ax[0].set_ylabel("P(k) [L^3]")
    ax[0].set_title("Initial-field power spectrum"); ax[0].legend(fontsize=8)
    ax[1].axhline(1.0, ls="--", c="k", lw=1)
    ax[1].semilogx(kc, ratio, "o-", ms=4, color="C0")
    ax[1].fill_between(kc, 1 - 1 / np.sqrt(nm), 1 + 1 / np.sqrt(nm),
                       color="C0", alpha=0.15, label=r"$\pm 1/\sqrt{N_{modes}}$")
    ax[1].set_xlabel("k [1/L]"); ax[1].set_ylabel("measured / theory")
    ax[1].set_ylim(0.7, 1.3); ax[1].set_title(f"ratio (median {med:.3f})")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(outdir, "wp2_pk_check.png")
    fig.savefig(out, dpi=120)
    print(f"[verify] saved {out}")
    return med, skew, exkurt


def one_sample(forward, initial_density, conf, N, seed, noise_frac,
               n_gal, gal_bias, noise_frac_v, want_clean, want_init,
               gen_pot=False, noise_frac_pot=0.2):
    """Generate (s, d_obs, sigma [, sparse v_los] [, potential field]) for a seed."""
    NCELL = N ** 3
    k_s, k_n, k_v, k_p = jax.random.split(jax.random.PRNGKey(int(seed)), 4)
    s = jax.random.normal(k_s, (NCELL,))
    d_clean, ptcl = forward(s)
    sigma = noise_frac * jnp.std(d_clean)
    d_obs = d_clean + sigma * jax.random.normal(k_n, d_clean.shape)
    out = {
        "s": np.asarray(s.reshape(N, N, N), np.float32),
        "d_obs": np.asarray(d_obs, np.float32),
        "sigma": np.float32(sigma),
    }
    if gen_pot:
        # full-grid velocity potential Phi (mass-weighted velocity -> div -> Poisson);
        # homoscedastic noise mirroring the density model (PoC oracle observable).
        phi_clean = np.asarray(velocity_potential(ptcl, conf, N))
        sigma_pot = float(noise_frac_pot * phi_clean.std())
        phi_noise = np.asarray(jax.random.normal(k_p, (N, N, N)))
        out["pot_obs"] = (phi_clean + sigma_pot * phi_noise).astype(np.float32)
        out["sigma_pot"] = np.float32(sigma_pot)
    if n_gal > 0:
        # sparse galaxy radial-velocity observable (biased tracer, real-space)
        d_np = np.asarray(d_clean)
        gidx, xg = select_galaxies(ptcl, conf, d_np, n_gal, int(seed) * 7 + 1, gal_bias)
        v_clean = np.asarray(predict_vlos(ptcl, gidx, xg, conf))
        sigma_v = float(noise_frac_v * v_clean.std())
        v_noise = np.asarray(jax.random.normal(k_v, (n_gal,)))
        out["gidx"] = gidx.astype(np.int64)
        out["xg"] = xg.astype(np.float32)
        out["v_obs"] = (v_clean + sigma_v * v_noise).astype(np.float32)
        out["sigma_v"] = np.float32(sigma_v)
    if want_clean:
        out["d_clean"] = np.asarray(d_clean, np.float32)
    if want_init:
        out["init_density"] = np.asarray(initial_density(s), np.float32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=64, help="grid size (N^3)")
    ap.add_argument("--n", type=int, default=128, help="number of samples in this run")
    ap.add_argument("--seed-start", type=int, default=0, help="first PRNG seed (disjoint per split)")
    ap.add_argument("--shard-size", type=int, default=128, help="samples per .npz shard")
    ap.add_argument("--noise-frac", type=float, default=0.2, help="sigma = noise_frac * std(F s)")
    ap.add_argument("--n-gal", type=int, default=0,
                    help="sparse galaxy v_los tracers per object (0=density-only, no v)")
    ap.add_argument("--gal-bias", type=float, default=1.5,
                    help="galaxy selection prob ~ (1+delta)^gal_bias (biased tracer)")
    ap.add_argument("--noise-frac-v", type=float, default=0.2,
                    help="sigma_v = noise_frac_v * std(v_los)")
    ap.add_argument("--gen-pot", action="store_true",
                    help="also store the full-grid z=0 velocity potential field (pot_obs)")
    ap.add_argument("--noise-frac-pot", type=float, default=0.2,
                    help="sigma_pot = noise_frac_pot * std(Phi)")
    ap.add_argument("--split", default="train", choices=["train", "val", "calib", "test"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32",
                    help="forward precision (storage is always float32)")
    ap.add_argument("--save-clean", action="store_true", help="also store noiseless d_clean")
    ap.add_argument("--save-init-density", action="store_true",
                    help="also store the linear initial density field")
    ap.add_argument("--compress", action="store_true", help="np.savez_compressed (smaller, slower)")
    ap.add_argument("--verify", type=int, default=0, metavar="NREAL",
                    help="run P(k)+Gaussianity check on NREAL realizations, then exit")
    args = ap.parse_args()

    dtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    N, NCELL = args.N, args.N ** 3
    outdir = os.path.join(args.out, args.split)
    os.makedirs(outdir, exist_ok=True)

    conf, cosmo, forward, initial_density = make_forward(N, dtype)
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]} | grid={N}^3 | "
          f"split={args.split} | dtype={args.dtype}")

    if args.verify > 0:
        verify_pk(initial_density, conf, cosmo, N, args.verify, outdir)
        return

    t0 = time.time()
    forward(jnp.zeros(NCELL, dtype))[0].block_until_ready()
    t_compile = time.time() - t0
    print(f"[compile] forward jit in {t_compile:.1f}s")

    meta = dict(N=N, noise_frac=args.noise_frac, dtype=args.dtype,
                ptcl_spacing=4.0, mesh_shape=1, cosmology="SimpleLCDM",
                forward="linear_modes -> lpt -> nbody -> scatter",
                target="s (whitened initial field); initial density = linear_modes(s)",
                input="d_obs (observed late-time matter density)",
                split=args.split, seed_start=args.seed_start, n=args.n,
                shard_size=args.shard_size, jax=jax.__version__,
                created=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    bytes_per_field = NCELL * 4
    n_fields = 2 + int(args.save_clean) + int(args.save_init_density)
    print(f"[plan] {args.n} samples, ~{n_fields * bytes_per_field / 1e6:.1f} MB/sample "
          f"-> ~{args.n * n_fields * bytes_per_field / 1e9:.2f} GB total (float32)")

    save = np.savez_compressed if args.compress else np.savez
    n_shards = (args.n + args.shard_size - 1) // args.shard_size
    s_mean = s_std = 0.0
    t_gen = time.time()
    done = 0
    for sh in range(n_shards):
        lo = sh * args.shard_size
        hi = min(lo + args.shard_size, args.n)
        m = hi - lo
        buf = {"s": np.empty((m, N, N, N), np.float32),
               "d_obs": np.empty((m, N, N, N), np.float32),
               "sigma": np.empty((m,), np.float32),
               "seed": np.empty((m,), np.int64)}
        if args.save_clean:
            buf["d_clean"] = np.empty((m, N, N, N), np.float32)
        if args.save_init_density:
            buf["init_density"] = np.empty((m, N, N, N), np.float32)
        if args.n_gal > 0:
            buf["gidx"] = np.empty((m, args.n_gal), np.int64)
            buf["xg"] = np.empty((m, args.n_gal, 3), np.float32)
            buf["v_obs"] = np.empty((m, args.n_gal), np.float32)
            buf["sigma_v"] = np.empty((m,), np.float32)
        if args.gen_pot:
            buf["pot_obs"] = np.empty((m, N, N, N), np.float32)
            buf["sigma_pot"] = np.empty((m,), np.float32)

        for j in range(m):
            seed = args.seed_start + lo + j
            rec = one_sample(forward, initial_density, conf, N, seed, args.noise_frac,
                             args.n_gal, args.gal_bias, args.noise_frac_v,
                             args.save_clean, args.save_init_density,
                             gen_pot=args.gen_pot, noise_frac_pot=args.noise_frac_pot)
            buf["s"][j] = rec["s"]
            buf["d_obs"][j] = rec["d_obs"]
            buf["sigma"][j] = rec["sigma"]
            buf["seed"][j] = seed
            if args.save_clean:
                buf["d_clean"][j] = rec["d_clean"]
            if args.save_init_density:
                buf["init_density"][j] = rec["init_density"]
            if args.n_gal > 0:
                buf["gidx"][j] = rec["gidx"]
                buf["xg"][j] = rec["xg"]
                buf["v_obs"][j] = rec["v_obs"]
                buf["sigma_v"][j] = rec["sigma_v"]
            if args.gen_pot:
                buf["pot_obs"][j] = rec["pot_obs"]
                buf["sigma_pot"][j] = rec["sigma_pot"]
            s_mean += float(rec["s"].mean())
            s_std += float(rec["s"].std())
            done += 1

        fname = os.path.join(outdir, f"shard_{args.seed_start + lo:09d}_{m:04d}.npz")
        save(fname, **buf)
        rate = done / (time.time() - t_gen)
        print(f"[shard {sh + 1}/{n_shards}] wrote {m} -> {os.path.basename(fname)} "
              f"({rate:.2f} samp/s, {done}/{args.n})")

    # quick sanity: s should be ~ N(0,1)
    print(f"[sanity] mean(s)~{s_mean / max(done,1):+.4f} (expect ~0), "
          f"std(s)~{s_std / max(done,1):.4f} (expect ~1)")
    print(f"[done] {done} samples in {time.time() - t_gen:.1f}s "
          f"(+{t_compile:.1f}s compile) -> {outdir}")


if __name__ == "__main__":
    main()
