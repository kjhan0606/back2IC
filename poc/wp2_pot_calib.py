#!/usr/bin/env python
"""CIRCLE potential-field calibration ablation: does the FULL-GRID z=0 velocity
potential likelihood reduce the LOW-k posterior OVER-CONFIDENCE?

Mirror of wp2_vel_calib.py but for (a) a COMBINED npz per arm (Z_mean shape
(NOBJ, P), all objects in one file) and (b) arbitrary P (N=32 PoC uses P=12).

Metric: z = (s_true - <s>_HMC)/sigma_post over the P lowest-|k| basis modes.
Pooled std(z): 1=calibrated, >1=over-confident. raw + LOO-rescaled (out-of-sample).
Honest: if the potential does not pull low-k std(z) toward 1, report that.

Unlike sparse v_los (which was null on the LOO metric), this is an ORACLE: a
full-grid, near-noiseless potential. So it answers whether the low-k problem is
information-limited (potential helps) or sampling-limited (even the oracle fails).
"""
import os, argparse, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def make_bands(P):
    """Low-k focused bands for arbitrary P (thirds + low-half + all)."""
    a = max(1, P // 4); b = max(a + 1, P // 2)
    bands = [(f"k0  (0-{a})", 0, a), (f"k1  ({a}-{b})", a, b),
             (f"k2  ({b}-{P})", b, P), (f"low (0-{b})", 0, b),
             (f"all (0-{P})", 0, P)]
    return bands


def load_Z(path):
    Z = np.load(path)["Z_mean"]
    return np.atleast_2d(Z)


def band_std(Z, lo, hi, rows=None):
    sub = Z[:, lo:hi] if rows is None else Z[np.ix_(rows, range(lo, hi))]
    return float(np.std(sub.ravel()))


def loo_band(Z, lo, hi):
    nobj = Z.shape[0]
    resc = []
    for o in range(nobj):
        others = np.delete(np.arange(nobj), o)
        f = band_std(Z, lo, hi, rows=others)
        resc.append(Z[o, lo:hi] / (f + 1e-12))
    return float(np.std(np.concatenate(resc)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dens", required=True, help="density-only combined npz (Z_mean (NOBJ,P))")
    ap.add_argument("--pot", required=True, help="density+potential combined npz")
    ap.add_argument("--out", default=os.path.join(HERE, "pot_calib_n32.png"))
    args = ap.parse_args()
    Zd, Zp = load_Z(args.dens), load_Z(args.pot)
    P = min(Zd.shape[1], Zp.shape[1])
    Zd, Zp = Zd[:, :P], Zp[:, :P]
    BANDS = make_bands(P)
    print(f"loaded density {Zd.shape}, +pot {Zp.shape}  (P={P}, NOBJ={Zd.shape[0]})\n")
    print(f"{'band':<12} {'raw_dens':>9} {'raw_pot':>9} {'Δraw':>7} | "
          f"{'LOO_dens':>9} {'LOO_pot':>9} {'ΔLOO':>7}")
    print("-" * 72)
    rows = []
    for name, lo, hi in BANDS:
        rd, rp = band_std(Zd, lo, hi), band_std(Zp, lo, hi)
        ld, lp = loo_band(Zd, lo, hi), loo_band(Zp, lo, hi)
        rows.append((name, rd, rp, ld, lp))
        print(f"{name:<12} {rd:>9.3f} {rp:>9.3f} {rp-rd:>+7.3f} | "
              f"{ld:>9.3f} {lp:>9.3f} {lp-ld:>+7.3f}")
    print("\nstd(z): 1.0 = calibrated, >1 = over-confident.")
    print("Hypothesis: full-grid potential pulls LOW-k std(z) toward 1.")

    sd, sp = Zd.std(0), Zp.std(0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(sd, "o-", ms=4, c="#3898EC", label="density-only")
    ax[0].plot(sp, "s-", ms=4, c="#4EC9B0", label="density + potential")
    ax[0].axhline(1, ls=":", c="gray")
    ax[0].set_xlabel("basis mode index (low-k -> high-k)"); ax[0].set_ylabel("std(z)")
    ax[0].set_title("Per-mode calibration (1=ideal, >1 over-confident)")
    ax[0].legend(); ax[0].grid(alpha=.3)
    names = [r[0] for r in rows]; x = np.arange(len(names))
    ax[1].bar(x - 0.2, [r[3] for r in rows], 0.4, color="#3898EC", label="LOO density")
    ax[1].bar(x + 0.2, [r[4] for r in rows], 0.4, color="#4EC9B0", label="LOO +potential")
    ax[1].axhline(1, ls=":", c="gray")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax[1].set_ylabel("LOO-rescaled std(z)"); ax[1].set_title("Out-of-sample calibration by band")
    ax[1].legend()
    fig.suptitle(f"CIRCLE N=32 calibration: full-grid velocity potential vs density-only "
                 f"({Zd.shape[0]} obj, P={P} HMC)", fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    np.savez(os.path.splitext(args.out)[0] + ".npz",
             std_dens=sd, std_pot=sp, bands=[r[0] for r in rows],
             raw_dens=[r[1] for r in rows], raw_pot=[r[2] for r in rows],
             loo_dens=[r[3] for r in rows], loo_pot=[r[4] for r in rows])
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
