#!/usr/bin/env python
"""N=32 convergence diagnostic for the density vs density+potential ablation.

Combined npz per arm (Z_mean (NOBJ,P)) + per-object trace npy (S,P) in basis-
projection space. Recover per-mode truth:  a_true = chain.mean(0) + Zmean*chain.std(0)

Per arm over low-k band [0:HI]:
  z_full / z_h1 / z_h2 : split-half std(z); monotone z_h1>z_h2>z_full + low ess
                         => still under-converged (not a genuine bias).
  resid_rms vs within  : resid ~ within with large z => stuck modes (conv artifact).
  ess_med              : median low-k effective sample size.
"""
import os, argparse, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def zstd(a_true, chain, lo, hi):
    m, s = chain.mean(0), chain.std(0) + 1e-12
    return float(np.std(((a_true - m) / s)[lo:hi]))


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


def analyze(zm_row, tr_path, lo, hi):
    tr = np.load(tr_path).astype(np.float64)
    S = tr.shape[0]; h = S // 2
    cmean, cstd = tr.mean(0), tr.std(0)
    a_true = cmean + zm_row * cstd
    resid = (a_true - cmean)[lo:hi]
    return dict(
        z_full=zstd(a_true, tr, lo, hi), z_h1=zstd(a_true, tr[:h], lo, hi),
        z_h2=zstd(a_true, tr[h:], lo, hi),
        resid_rms=float(np.sqrt(np.mean(resid ** 2))),
        within=float(np.sqrt(np.mean((cstd[lo:hi]) ** 2))),
        ess_med=float(np.median([ess_1d(tr[:, j]) for j in range(lo, hi)])), S=S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--dir", default=os.path.join(HERE, "data32_pot"))
    ap.add_argument("--dens-tag", default="Pdens")
    ap.add_argument("--pot-tag", default="Ppot")
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=6, help="low-k band upper index")
    args = ap.parse_args()
    N, lo, hi = args.N, args.lo, args.hi
    Zd = np.atleast_2d(np.load(os.path.join(args.dir, f"wp2_hybrid_n{N}_{args.dens_tag}.npz"))["Z_mean"])
    Zp = np.atleast_2d(np.load(os.path.join(args.dir, f"wp2_hybrid_n{N}_{args.pot_tag}.npz"))["Z_mean"])
    nobj = min(Zd.shape[0], Zp.shape[0])
    print(f"N={N} low-k modes [{lo}:{hi}]  nobj={nobj}\n")
    hdr = (f"{'obj':>4}| {'zf_d':>6}{'zf_p':>6} || "
           f"{'zh1_p':>6}{'zh2_p':>6}{'zf_p':>6} | "
           f"{'rsd_p':>6}{'wth_p':>6} | {'essd':>5}{'essp':>5}")
    print(hdr); print("-" * len(hdr))
    rows = []
    for o in range(nobj):
        td = os.path.join(args.dir, f"wp2_trace_n{N}_{args.dens_tag}_obj{o}.npy")
        tp = os.path.join(args.dir, f"wp2_trace_n{N}_{args.pot_tag}_obj{o}.npy")
        if not (os.path.exists(td) and os.path.exists(tp)):
            print(f"{o:>4}| (missing trace)"); continue
        D = analyze(Zd[o], td, lo, hi); Pv = analyze(Zp[o], tp, lo, hi)
        rows.append((o, D, Pv))
        flag = "  <== blow-up" if Pv['z_full'] > 1.6 * max(D['z_full'], 1.0) else ""
        conv = "  [not-converged]" if (Pv['z_h1'] > 1.3 * Pv['z_h2'] and Pv['ess_med'] < 40) else ""
        print(f"{o:>4}| {D['z_full']:>6.2f}{Pv['z_full']:>6.2f} || "
              f"{Pv['z_h1']:>6.2f}{Pv['z_h2']:>6.2f}{Pv['z_full']:>6.2f} | "
              f"{Pv['resid_rms']:>6.3f}{Pv['within']:>6.3f} | "
              f"{D['ess_med']:>5.1f}{Pv['ess_med']:>5.1f}{flag}{conv}")
    if rows:
        zd = np.array([r[1]['z_full'] for r in rows])
        zp = np.array([r[2]['z_full'] for r in rows])
        print(f"\nper-obj low-k z_full mean: dens={zd.mean():.2f}  pot={zp.mean():.2f}  "
              f"median: dens={np.median(zd):.2f} pot={np.median(zp):.2f}")
    print("\nread: zh1>zh2>zf monotone + low ess => still under-converged (not bias)")
    print("      resid~within with large z       => stuck modes, convergence artifact")


if __name__ == "__main__":
    main()
