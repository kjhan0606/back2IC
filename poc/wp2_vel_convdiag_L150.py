#!/usr/bin/env python
"""L150 (warmup 150 + 120 samples) convergence diagnostic for the matched
density-only vs density+v_los HMC re-run (12 objects, N=128, P=64).

Trace = a_samp (S=120, P=64) in s-PROJECTION space (NOT z). npz reports
Z_mean = (a_true - chain.mean)/chain.std, so recover the per-mode truth:
    a_true = chain.mean(0) + Zmean_npz * chain.std(0)

Then per arm, low-k band [0:12]:
  z_full / z_h1 / z_h2 : split-half std(z); monotonic z_h1>z_h2>z_full + low ess
                         => still under-converged (warm-start transient).
  resid_rms vs within  : if resid ~ within and z_full large => under-convergence
                         (a few stuck modes), NOT genuine bias.
  ess_med              : median low-k effective sample size (of S=120).

Honest read: a blown-up z that is shrinking across halves with low ess is a
convergence artifact, not a velocity-induced bias.
"""
import os, glob, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "data128_vel")
LO, HI = 0, 12

DENS_NPZ = os.path.join(DAT, "wp2_hybrid_n128_L150densg{o}.npz")
VEL_NPZ = os.path.join(DAT, "wp2_hybrid_n128_L150velg{o}.npz")
DENS_TR = os.path.join(DAT, "wp2_trace_n128_L150densg{o}_obj{o}.npy")
VEL_TR = os.path.join(DAT, "wp2_trace_n128_L150velg{o}_obj{o}.npy")


def zstd(a_true, chain):
    m, s = chain.mean(0), chain.std(0) + 1e-12
    return float(np.std(((a_true - m) / s)[LO:HI]))


def ess_1d(x):
    n = len(x); x = x - x.mean(); v = np.dot(x, x) / n
    if v == 0:
        return float(n)
    acf = np.correlate(x, x, "full")[n - 1:] / (v * n)
    s = 1.0
    for k in range(1, n):
        if acf[k] <= 0:
            break
        s += 2 * acf[k]
    return float(n / max(s, 1e-6))


def analyze(npz_path, tr_path):
    zm = np.load(npz_path)["Z_mean"].ravel()
    tr = np.load(tr_path).astype(np.float64)
    S = tr.shape[0]; h = S // 2
    cmean, cstd = tr.mean(0), tr.std(0)
    a_true = cmean + zm * cstd
    resid = (a_true - cmean)[LO:HI]
    return dict(
        z_full=zstd(a_true, tr), z_h1=zstd(a_true, tr[:h]), z_h2=zstd(a_true, tr[h:]),
        resid_rms=float(np.sqrt(np.mean(resid ** 2))),
        within=float(np.sqrt(np.mean((cstd[LO:HI]) ** 2))),
        ess_med=float(np.median([ess_1d(tr[:, j]) for j in range(LO, HI)])),
        S=S,
    )


def main():
    objs = sorted(int(f.split("L150velg")[1].split("_")[0])
                  for f in glob.glob(VEL_TR.replace("{o}", "*")))
    print(f"L150 low-k modes [{LO}:{HI}]  objs={objs}\n")
    hdr = (f"{'obj':>4}| {'zf_d':>6}{'zf_v':>6} || "
           f"{'zh1_v':>6}{'zh2_v':>6}{'zf_v':>6} | "
           f"{'rsd_v':>6}{'wth_v':>6} | {'essd':>5}{'essv':>5}")
    print(hdr); print("-" * len(hdr))
    rows = []
    for o in objs:
        try:
            D = analyze(DENS_NPZ.format(o=o), DENS_TR.format(o=o))
            V = analyze(VEL_NPZ.format(o=o), VEL_TR.format(o=o))
        except FileNotFoundError as e:
            print(f"{o:>4}| (missing: {os.path.basename(str(e).split(chr(39))[1]) if chr(39) in str(e) else e})")
            continue
        rows.append((o, D, V))
        flag = "  <== blow-up" if V['z_full'] > 1.6 * max(D['z_full'], 1.0) else ""
        conv = "  [not-converged]" if (V['z_h1'] > 1.3 * V['z_h2'] and V['ess_med'] < 40) else ""
        print(f"{o:>4}| {D['z_full']:>6.2f}{V['z_full']:>6.2f} || "
              f"{V['z_h1']:>6.2f}{V['z_h2']:>6.2f}{V['z_full']:>6.2f} | "
              f"{V['resid_rms']:>6.3f}{V['within']:>6.3f} | "
              f"{D['ess_med']:>5.1f}{V['ess_med']:>5.1f}{flag}{conv}")
    if rows:
        zd = np.array([r[1]['z_full'] for r in rows])
        zv = np.array([r[2]['z_full'] for r in rows])
        print(f"\nper-obj low-k z_full mean: dens={zd.mean():.2f}  vel={zv.mean():.2f}  "
              f"median: dens={np.median(zd):.2f} vel={np.median(zv):.2f}")
    print("\nread: zh1>zh2>zf monotone + low ess => still under-converged (not bias)")
    print("      resid~within with large z       => stuck modes, convergence artifact")


if __name__ == "__main__":
    main()
