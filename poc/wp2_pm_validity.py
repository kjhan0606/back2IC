#!/usr/bin/env python
"""CIRCLE WP2 -- physical-validity checks for the differentiable-PM training data.

Two honest checks that bound where the PM forward model can be trusted as a
data generator / likelihood:

  (A) Displacement-bounded box size.
      rms Zel'dovich displacement  sigma_d(3D) = sqrt( (1/2pi^2) int P_lin(k) dk ).
      Particles move ~sigma_d over the age of the universe; the box must satisfy
      L >~ 2-3 * sigma_d or long-wavelength bulk-flow modes are missing and the
      evolution (hence the training pairs) is biased. We compute sigma_d from
      pmwd's own linear power and report L/sigma_d for the PoC / curriculum boxes.

  (B) PM resolution cutoff k_max (force-mesh convergence).
      No N-body / halofit is available in this env, so we test PM against itself:
      evolve the SAME initial field to a=1 at increasing force-mesh refinement
      (mesh_shape = 1,2,3,4) and measure the nonlinear matter P(k). Where the
      coarse run suppresses power relative to the finest run, PM is
      resolution-limited; the convergence scale brackets the trustworthy k range.
      We also overlay linear theory to show the linear->nonlinear transition.
      HONEST CAVEAT: even the finest PM under-resolves true nonlinear power
      (PM makes no halos); this is internal convergence, not absolute accuracy.

Run (a10):
  srun -p a10 --gres=gpu:1 -c 8 -t 00:20:00 -J pmvalid \
       $PY -u wp2_pm_validity.py --out /home/kjhan/BACKUP/CIRCLE/poc
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import argparse
import numpy as np
import jax
import jax.numpy as jnp
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, linear_power, lpt, nbody, scatter)


def measure_pk(delta, box_size):
    """Binned P(k) of an overdensity cube using the verified convention."""
    n = delta.shape[0]
    dx = box_size / n
    V = box_size ** 3
    cell_vol = dx ** 3
    kx = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    kz = 2 * np.pi * np.fft.rfftfreq(n, d=dx)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
    dk = np.fft.rfftn(delta) * cell_vol
    P = (np.abs(dk) ** 2) / V
    kf = 2 * np.pi / box_size
    kny = np.pi / dx
    bins = np.arange(0.5 * kf, kny, kf)
    m = kk > 0
    idx = np.digitize(kk[m], bins)
    kc, pm, nm = [], [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() < 1:
            continue
        kc.append(float(kk[m][sel].mean()))
        pm.append(float(P[m][sel].mean()))
        nm.append(int(sel.sum()))
    return np.array(kc), np.array(pm), np.array(nm), kny


def check_displacement(N_ref=64, spacing=4.0):
    """(A) sigma_d from pmwd linear power; report L/sigma_d for boxes of interest."""
    conf = Configuration(ptcl_spacing=spacing, ptcl_grid_shape=(N_ref,) * 3,
                         mesh_shape=1, float_dtype=jnp.float64)
    cosmo = boltzmann(SimpleLCDM(conf), conf)
    # integrate P_lin(k) dk over a wide range (length unit = Mpc, h=0.7)
    k = np.logspace(-4, 1.3, 4000)               # 1e-4 .. ~20 /Mpc
    P = np.asarray(linear_power(jnp.asarray(k), 1.0, cosmo, conf))
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    integ = _trapz(P * k, np.log(k))             # int P dk = int P k dlnk
    sig3d = float(np.sqrt(integ / (2 * np.pi ** 2)))
    sig1d = sig3d / np.sqrt(3.0)
    h = 0.7
    print("\n================ (A) displacement / box ================")
    print(f"sigma_d(3D) = {sig3d:7.3f} Mpc  = {sig3d*h:6.3f} Mpc/h")
    print(f"sigma_d(1D) = {sig1d:7.3f} Mpc  = {sig1d*h:6.3f} Mpc/h")
    print(f"(rule of thumb: L >~ 2-3 x sigma_d(3D) = "
          f"{2*sig3d:.1f}-{3*sig3d:.1f} Mpc = {2*sig3d*h:.1f}-{3*sig3d*h:.1f} Mpc/h)")
    print(f"\n{'config':>16} {'box[Mpc]':>9} {'box[Mpc/h]':>11} "
          f"{'L/sig3d':>8}  verdict")
    rows = [("PoC N=16 sp=4", 16, 4.0), ("PoC N=32 sp=4", 32, 4.0),
            ("curric N=32 sp=4", 32, 4.0), ("curric N=64 sp=4", 64, 4.0),
            ("curric N=128 sp=4", 128, 4.0), ("curric N=256 sp=4", 256, 4.0)]
    out = []
    for name, N, sp in rows:
        L = N * sp
        r = L / sig3d
        verdict = ("OK (>3x)" if r >= 3 else
                   "marginal (2-3x)" if r >= 2 else "TOO SMALL (<2x)")
        print(f"{name:>16} {L:9.1f} {L*h:11.1f} {r:8.2f}  {verdict}")
        out.append((name, L, r, verdict))
    return sig3d, out


def check_resolution(box=256.0, Ns=(32, 64, 128, 192), mesh_mult=2,
                     n_real=3, seed0=12345):
    """(B) PARTICLE-resolution convergence of nonlinear matter P(k) at a=1.

    The physical resolution knob is the particle number N at FIXED box (force
    mesh tied to it, mesh_mult x particle grid). Refining the force mesh below
    the interparticle spacing only injects discreteness noise (see earlier run),
    so we vary N and call the finest N the truth proxy. Averaged over n_real
    realizations to suppress low-k cosmic-variance scatter.
    """
    print("\n================ (B) PM resolution cutoff (vary N @ fixed box) ====")
    print(f"box={box:.0f} Mpc, mesh = {mesh_mult} x particle grid, "
          f"{n_real} realizations averaged")
    curves = []
    cosmo_ref = conf_ref = None
    for N in Ns:
        sp = box / N
        conf = Configuration(ptcl_spacing=sp, ptcl_grid_shape=(N,) * 3,
                             mesh_shape=mesh_mult, float_dtype=jnp.float64)
        cosmo = boltzmann(SimpleLCDM(conf), conf)
        if cosmo_ref is None:
            cosmo_ref, conf_ref = cosmo, conf
        Psum = kc = nm = kny = None
        stds = []
        for r in range(n_real):
            s = jax.random.normal(jax.random.PRNGKey(seed0 + 1000 * N + r),
                                  (N ** 3,))
            lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
            ptcl, obs = lpt(lin, cosmo, conf)
            ptcl, obs = nbody(ptcl, obs, cosmo, conf)
            dens = np.asarray(scatter(ptcl, conf))
            delta = dens / dens.mean() - 1.0
            stds.append(delta.std())
            kc, pm, nm, kny = measure_pk(delta, box)
            Psum = pm if Psum is None else Psum + pm
        P = Psum / n_real
        nyq_ptcl = np.pi * N / box     # particle Nyquist
        curves.append(dict(N=N, sp=sp, k=kc, P=P, kny=kny, nyq_ptcl=nyq_ptcl))
        print(f"[N={N:4d}] sp={sp:5.2f}Mpc force-mesh={conf.mesh_shape[0]}^3 "
              f"k_ny,ptcl={nyq_ptcl:.3f} delta.std={np.mean(stds):.3f} "
              f"nbins={len(kc)}")

    fine = curves[-1]
    kc0 = curves[0]["k"]
    Plin = np.asarray(linear_power(jnp.asarray(kc0), 1.0, cosmo_ref, conf_ref))
    Pf = np.interp(kc0, fine["k"], fine["P"])

    print(f"\n{'k':>8} " + " ".join(f"N={c['N']:<8d}" for c in curves)
          + "   (P_nl/P_lin; * = coarse >10% below finest N)")
    cutoffs = {c["N"]: None for c in curves[:-1]}
    for i, kv in enumerate(kc0):
        line = f"{kv:8.4f} "
        for c in curves:
            Pi = np.interp(kv, c["k"], c["P"])
            below = (c is not fine) and (Pi < 0.9 * Pf[i])
            line += f"{Pi/Plin[i]:8.3f}{'*' if below else ' '} "
            if (c is not fine) and below and cutoffs[c["N"]] is None \
               and kv < fine["kny"]:
                cutoffs[c["N"]] = kv
        print(line)
    print("\n[cutoff] each coarse N departs >10% below finest N at:")
    for N, kcut in cutoffs.items():
        if kcut:
            print(f"   N={N:4d} (sp={box/N:.2f}Mpc): k_max ~ {kcut:.3f} /Mpc "
                  f"= {kcut*0.7:.3f} h/Mpc")
        else:
            print(f"   N={N:4d}: converged to finest over measured range")
    print("[note] finest N is a truth PROXY; PM makes no halos, so true "
          "nonlinear power is still higher at the smallest scales.")
    return curves, kc0, Plin, cutoffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--spacing", type=float, default=4.0)
    args = ap.parse_args()
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]}")

    sig3d, boxrows = check_displacement(spacing=args.spacing)
    curves, kc0, Plin, cutoffs = check_resolution()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].loglog(kc0, Plin, "k--", lw=1.5, label="linear (a=1)")
    for c in curves:
        ax[0].loglog(c["k"], c["P"], "-", lw=1.4,
                     label=f"PM N={c['N']} (sp={c['sp']:.1f}Mpc)")
    ax[0].set_xlabel("k [1/Mpc]"); ax[0].set_ylabel("P(k) [Mpc$^3$]")
    ax[0].set_title("(B) nonlinear matter P(k): particle-resolution convergence")
    ax[0].legend(fontsize=7)

    fine = curves[-1]
    Pf = np.interp(kc0, fine["k"], fine["P"])
    for c in curves[:-1]:
        Pi = np.interp(kc0, c["k"], c["P"])
        ax[1].semilogx(kc0, Pi / Pf, "-", lw=1.4, label=f"N={c['N']} / N={fine['N']}")
        kcut = cutoffs.get(c["N"])
        if kcut:
            ax[1].axvline(kcut, ls=":", lw=1.0)
    ax[1].axhline(1.0, ls="--", c="k", lw=1)
    ax[1].axhline(0.9, ls=":", c="C3", lw=1, label="-10%")
    ax[1].set_ylim(0.4, 1.15); ax[1].set_xlabel("k [1/Mpc]")
    ax[1].set_ylabel(f"P / P(N={fine['N']})")
    ax[1].set_title(f"(B) convergence vs finest N; sigma_d(3D)={sig3d:.1f} Mpc")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(args.out, "wp2_pm_validity.png")
    fig.savefig(out, dpi=120)
    print(f"\n[fig] saved {out}")


if __name__ == "__main__":
    main()
