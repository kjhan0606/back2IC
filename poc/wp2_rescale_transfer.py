#!/usr/bin/env python
"""
Single-universe rescale transfer (CIRCLE gate 3).

Problem: calibration was established by POOLING 12 mock objects + LOO. A real
Local Universe is ONE realization -> can't pool, can't LOO. We need a rescale
RULE learned from the mock suite that transfers to a single unseen object.

Key idea: LOO IS the single-universe transfer test. Each fold rescales a
held-out object by the factor learned from the OTHER 11 -> exactly "apply the
mock-derived factor to one new real universe". So:
  - the transferable object is a k-RESOLVED rescale profile R(band) learned
    from the mock pool;
  - the EXPECTED real-universe calibration = the out-of-sample (LOO) std(z')
    after applying it;
  - the calibration constant's own uncertainty = jackknife scatter of R(band)
    across mock subsets.

Input: wp2_hybrid_n128_pk64g{0..11}.npz, each with Z_mean (1,64) = z over the
P=64 lowest-|k| modes (column index ~ increasing k; convention 0-11 = low-k).
"""
import numpy as np

NOBJ = 12
P = 64
# k-bands by basis-column index (the established low/mid split refined).
BANDS = [("k0  (0-3)",   0,  4),
         ("k1  (4-11)",  4, 12),
         ("k2  (12-31)",12, 32),
         ("k3  (32-63)",32, 64),
         ("low (0-11)",  0, 12),
         ("mid (12-63)",12, 64),
         ("all (0-63)",  0, 64)]

def load_Z():
    Z = np.zeros((NOBJ, P))
    for o in range(NOBJ):
        Z[o] = np.load(f"wp2_hybrid_n128_pk64g{o}.npz")["Z_mean"].ravel()
    return Z

def band_std(Z, lo, hi, rows=None):
    """Pooled std(z) over (objects x modes) in a column band."""
    sub = Z[:, lo:hi] if rows is None else Z[np.ix_(rows, range(lo, hi))]
    return float(np.std(sub.ravel()))

def loo_band(Z, lo, hi):
    """Out-of-sample calibration: hold out each object, rescale its z in the
    band by the std learned from the OTHER objects, pool the held-out z'."""
    resc = []
    for o in range(NOBJ):
        others = np.delete(np.arange(NOBJ), o)
        f = band_std(Z, lo, hi, rows=others)        # factor from mock pool (no o)
        resc.append(Z[o, lo:hi] / f)                # applied to the unseen object
    return float(np.std(np.concatenate(resc)))

def jackknife_factor(Z, lo, hi):
    """Spread of the learned rescale factor R when one mock object is dropped
    -> systematic uncertainty on the transferable calibration constant."""
    fs = [band_std(Z, lo, hi, rows=np.delete(np.arange(NOBJ), o))
          for o in range(NOBJ)]
    fs = np.array(fs)
    return float(fs.mean()), float(fs.std())

def main():
    Z = load_Z()
    print("=== 12-object P=64 z_mean loaded:", Z.shape, "===\n")

    print(f"{'band':<12} {'raw std(z)':>10} {'R factor':>10} {'+-jk':>7} "
          f"{'LOO std(z)':>11}")
    print("-" * 54)
    for name, lo, hi in BANDS:
        raw = band_std(Z, lo, hi)
        Rm, Rs = jackknife_factor(Z, lo, hi)
        loo = loo_band(Z, lo, hi)
        print(f"{name:<12} {raw:>10.3f} {Rm:>10.3f} {Rs:>7.3f} {loo:>11.3f}")

    print("\nInterpretation:")
    print("  R factor    = transferable rescale constant (divide posterior std by R)")
    print("  +-jk        = jackknife scatter of R across mock subsets (systematic")
    print("                on the constant -> propagates to real-universe error bars)")
    print("  LOO std(z)  = EXPECTED single-universe calibration after transfer")
    print("                (out-of-sample; 1.0 = perfectly calibrated)")

    # Per-object out-of-sample residual in the science (mid-k) band: which mock
    # object would be worst-calibrated as a stand-in single universe?
    lo, hi = 12, 64
    print("\nPer-object mid-k residual |z'| after transfer (LOO factor):")
    for o in range(NOBJ):
        f = band_std(Z, lo, hi, rows=np.delete(np.arange(NOBJ), o))
        zr = Z[o, lo:hi] / f
        print(f"  obj{o:2d}: std(z')={np.std(zr):.3f}")

if __name__ == "__main__":
    main()
