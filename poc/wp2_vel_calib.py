#!/usr/bin/env python
"""CIRCLE v_los calibration ablation: does the sparse galaxy radial-velocity
likelihood reduce the LOW-k posterior OVER-CONFIDENCE?

The calibration metric is z = (s_true - <s>_HMC) / sigma_post over the P=64
lowest-|k| basis modes. Perfectly calibrated -> pooled std(z) = 1; std(z) > 1
means the posterior is over-confident (error bars too small). The N=128
density-only HMC was ~over-confident at low-k (the modes velocity should help).

Compares:
  baseline (density-only HMC) : wp2_hybrid_n128_pk64g{o}.npz   [reused, same seeds]
  +v_los   (density+v HMC)    : data128_vel/wp2_hybrid_n128_pk64velg{o}.npz
Both: Z_mean (1,64) per object. Pooled over the 12 objects, by k-band, raw and
LOO-rescaled std(z). Honest: if velocity does not pull low-k std(z) toward 1,
report that.
"""
import os, argparse, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NOBJ, P = 12, 64
BANDS = [("k0  (0-3)", 0, 4), ("k1  (4-11)", 4, 12), ("k2  (12-31)", 12, 32),
         ("k3  (32-63)", 32, 64), ("low (0-11)", 0, 12), ("mid (12-63)", 12, 64),
         ("all (0-63)", 0, 64)]


def load_Z(pattern):
    Z = np.zeros((NOBJ, P))
    for o in range(NOBJ):
        Z[o] = np.load(pattern.format(o=o))["Z_mean"].ravel()
    return Z


def band_std(Z, lo, hi, rows=None):
    sub = Z[:, lo:hi] if rows is None else Z[np.ix_(rows, range(lo, hi))]
    return float(np.std(sub.ravel()))


def loo_band(Z, lo, hi):
    resc = []
    for o in range(NOBJ):
        others = np.delete(np.arange(NOBJ), o)
        f = band_std(Z, lo, hi, rows=others)
        resc.append(Z[o, lo:hi] / f)
    return float(np.std(np.concatenate(resc)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dens", default=os.path.join(HERE, "wp2_hybrid_n128_pk64g{o}.npz"),
                    help="baseline density-only npz pattern with {o}")
    ap.add_argument("--vel", default=os.path.join(HERE, "data128_vel",
                                                  "wp2_hybrid_n128_pk64velg{o}.npz"),
                    help="+v_los npz pattern with {o}")
    ap.add_argument("--out", default=os.path.join(HERE, "vel_calib_n128.png"))
    args = ap.parse_args()
    Zd = load_Z(args.dens)            # baseline (density-only)
    Zv = load_Z(args.vel)             # density + v_los
    print(f"loaded baseline {Zd.shape}, +vel {Zv.shape}\n")
    print(f"{'band':<12} {'raw_dens':>9} {'raw_vel':>9} {'Δraw':>7} | "
          f"{'LOO_dens':>9} {'LOO_vel':>9} {'ΔLOO':>7}")
    print("-" * 72)
    rows = []
    for name, lo, hi in BANDS:
        rd, rv = band_std(Zd, lo, hi), band_std(Zv, lo, hi)
        ld, lv = loo_band(Zd, lo, hi), loo_band(Zv, lo, hi)
        rows.append((name, rd, rv, ld, lv))
        print(f"{name:<12} {rd:>9.3f} {rv:>9.3f} {rv-rd:>+7.3f} | "
              f"{ld:>9.3f} {lv:>9.3f} {lv-ld:>+7.3f}")
    print("\nstd(z): 1.0 = calibrated, >1 = over-confident.")
    print("Hypothesis: velocity pulls LOW-k std(z) toward 1 (less over-confident).")

    # per-mode raw std(z) curve (over-confidence vs mode index)
    sd = Zd.std(0); sv = Zv.std(0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(sd, "o-", ms=3, c="#3898EC", label="density-only")
    ax[0].plot(sv, "s-", ms=3, c="#D97757", label="density + v_los")
    ax[0].axhline(1, ls=":", c="gray")
    ax[0].set_xlabel("basis mode index (low-k -> high-k)"); ax[0].set_ylabel("std(z)")
    ax[0].set_title("Per-mode calibration (1=ideal, >1 over-confident)")
    ax[0].legend(); ax[0].grid(alpha=.3)
    # band summary bar
    names = [r[0] for r in rows]; x = np.arange(len(names))
    ax[1].bar(x-0.2, [r[3] for r in rows], 0.4, color="#3898EC", label="LOO density")
    ax[1].bar(x+0.2, [r[4] for r in rows], 0.4, color="#D97757", label="LOO +v_los")
    ax[1].axhline(1, ls=":", c="gray")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax[1].set_ylabel("LOO-rescaled std(z)"); ax[1].set_title("Out-of-sample calibration by band")
    ax[1].legend()
    fig.suptitle("CIRCLE N=128 calibration: sparse v_los vs density-only (12 obj, P=64 HMC)", fontsize=13)
    fig.tight_layout()
    out = args.out
    fig.savefig(out, dpi=130, bbox_inches="tight")
    np.savez(os.path.splitext(out)[0] + ".npz",
             std_dens=sd, std_vel=sv, bands=[r[0] for r in rows],
             raw_dens=[r[1] for r in rows], raw_vel=[r[2] for r in rows],
             loo_dens=[r[3] for r in rows], loo_vel=[r[4] for r in rows])
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
