#!/usr/bin/env python
"""Convergence diagnostic for the vel-HMC low-k blow-up (obj5,obj8 etc.).

Trace = a_samp (S=60 samples, P=64 modes) in s-PROJECTION space (NOT z).
The reported calibration is  Z_mean = (a_true - chain.mean) / chain.std  (npz).
So we recover the per-mode truth exactly:
    a_true = chain.mean(0) + Zmean_npz * chain.std(0)
and can then ask WHY std(z) blows up at low-k:

  (a) small denominator? -> chain stuck, within-chain std tiny -> z explodes
  (b) large residual?    -> posterior mean genuinely far from truth = bias

and whether that is converged, via split-half z:
    z_h1 = (a_true - chain[:h].mean)/chain[:h].std   (first half)
    z_h2 = (a_true - chain[h:].mean)/chain[h:].std   (second half)
  std(z_h1) ~ std(z_h2) ~ std(z_full), all large  -> STABLE bias (real)
  std(z_h1) and std(z_h2) very different           -> NOT converged (unreliable z)

Low-k band = modes [0:12].
"""
import os, glob, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LO, HI = 0, 12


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


def analyze(trace, zmean_npz):
    S = trace.shape[0]; h = S // 2
    cmean, cstd = trace.mean(0), trace.std(0)
    a_true = cmean + zmean_npz * cstd                # exact per-mode truth
    resid = (a_true - cmean)[LO:HI]                  # = zmean_npz*cstd at low-k
    lk_std = cstd[LO:HI]
    return dict(
        z_full=zstd(a_true, trace),
        z_h1=zstd(a_true, trace[:h]),
        z_h2=zstd(a_true, trace[h:]),
        resid_rms=float(np.sqrt(np.mean(resid ** 2))),     # bias size (s units)
        within=float(np.sqrt(np.mean(lk_std ** 2))),       # error-bar size (s units)
        ess_med=float(np.median([ess_1d(trace[:, j]) for j in range(LO, HI)])),
    )


def main():
    objs = sorted(int(f.split("velg")[1].split("_")[0])
                  for f in glob.glob(os.path.join(HERE, "data128_vel",
                                                  "wp2_trace_n128_pk64velg*_obj*.npy")))
    print(f"low-k modes [{LO}:{HI}]  objs={objs}\n")
    hdr = (f"{'obj':>4}| {'std(z)d':>7}{'std(z)v':>7} || "
           f"{'zfull_v':>7}{'zh1_v':>6}{'zh2_v':>6} | "
           f"{'resid_v':>7}{'within_v':>8}{'rd, base':>9} | {'ess_v':>5}")
    print(hdr); print("-" * len(hdr))
    for o in objs:
        zd = np.load(os.path.join(HERE, f"wp2_hybrid_n128_pk64g{o}.npz"))["Z_mean"].ravel()
        zv = np.load(os.path.join(HERE, "data128_vel",
                                  f"wp2_hybrid_n128_pk64velg{o}.npz"))["Z_mean"].ravel()
        td = np.load(os.path.join(HERE, f"wp2_trace_n128_pk64g{o}_obj{o}.npy")).astype(np.float64)
        tv = np.load(os.path.join(HERE, "data128_vel",
                                  f"wp2_trace_n128_pk64velg{o}_obj{o}.npy")).astype(np.float64)
        D = analyze(td, zd); V = analyze(tv, zv)
        flag = "  <== blow-up" if V['z_full'] > 1.6 * max(D['z_full'], 1.0) else ""
        print(f"{o:>4}| {D['z_full']:>7.2f}{V['z_full']:>7.2f} || "
              f"{V['z_full']:>7.2f}{V['z_h1']:>6.2f}{V['z_h2']:>6.2f} | "
              f"{V['resid_rms']:>7.3f}{V['within']:>8.3f}{D['resid_rms']:>9.3f} | "
              f"{V['ess_med']:>5.1f}{flag}")
    print("\nread: blow-up + (resid_v >> resid_base, within_v normal) => GENUINE BIAS")
    print("      blow-up + (within_v tiny)                            => shrunk error bars")
    print("      zh1 vs zh2 very different                            => NOT converged")


if __name__ == "__main__":
    main()
