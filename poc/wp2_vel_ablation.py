#!/usr/bin/env python
"""CIRCLE v_los ablation: does a sparse galaxy radial-velocity likelihood improve
the FINAL->IC inverse reconstruction, especially at the large scales?

Compares two MAP reconstructions of the SAME N=32 test objects:
  - density-only          wp2_map_n32_dens_obj{o}.npy
  - density + sparse v_los wp2_map_n32_vel_obj{o}.npy
against the true IC s (data32_vel/test shard). Metric = IC-space cross-correlation
r_IC(k) and amplitude ratio sqrt(P_map/P_true), pooled over objects, by k-band.

Honest reporting: if +vel does not lift low-k r_IC / amplitude, say so.
"""
import os, glob, argparse, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# set by main(); module-level so helpers can read them
N, BOX, kf, DATA = 32, 128.0, 2 * np.pi / 128.0, os.path.join(HERE, "data32_vel")


def load_true():
    f = sorted(glob.glob(os.path.join(DATA, "test", "shard_*.npz")))[0]
    z = np.load(f)
    return z["s"].astype(np.float64)          # (nobj, N, N, N)


def xspec(a, b):
    fa = np.fft.rfftn(a); fb = np.fft.rfftn(b)
    kx = np.fft.fftfreq(N, d=1.0/N); kz = np.fft.rfftfreq(N, d=1.0/N)*N
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    km = np.sqrt(KX**2+KY**2+KZ**2)*kf
    Pa = (fa*fa.conj()).real; Pb = (fb*fb.conj()).real; C = (fa*fb.conj()).real
    return km.ravel(), Pa.ravel(), Pb.ravel(), C.ravel()


def pooled_rk(true_list, map_list):
    """Pool |delta_k|^2 and cross power over all objects, then bin -> r_IC(k), ratio."""
    kb = np.arange(1, N//2+1)*kf
    edg = np.concatenate([[0.5*kf], (kb[:-1]+kb[1:])/2, [kb[-1]+0.5*kf]])
    SPt = np.zeros(len(kb)); SPm = np.zeros(len(kb)); SC = np.zeros(len(kb)); NB = np.zeros(len(kb))
    for st, sm in zip(true_list, map_list):
        km, Pt, Pm, C = xspec(st, sm)
        idx = np.digitize(km, edg) - 1
        for b in range(len(kb)):
            m = idx == b
            if m.any():
                SPt[b]+=Pt[m].sum(); SPm[b]+=Pm[m].sum(); SC[b]+=C[m].sum(); NB[b]+=m.sum()
    r = SC/np.sqrt(SPt*SPm); ratio = np.sqrt(SPm/SPt)
    return kb, r, ratio


def main():
    global N, BOX, kf, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--box", type=float, default=128.0)
    ap.add_argument("--data", default=os.path.join(HERE, "data32_vel"))
    ap.add_argument("--tdens", default="dens", help="tag for density-only MAP files")
    ap.add_argument("--tvel", default="vel", help="tag for density+v_los MAP files")
    args = ap.parse_args()
    N, BOX, kf, DATA = args.N, args.box, 2 * np.pi / args.box, args.data
    tag_of = {"dens": args.tdens, "vel": args.tvel}

    s_true = load_true()
    # only objects that have BOTH dens and vel MAPs (ablation may run a subset)
    objs = [o for o in range(s_true.shape[0])
            if os.path.exists(os.path.join(DATA, f"wp2_map_n{N}_{args.tdens}_obj{o}.npy"))
            and os.path.exists(os.path.join(DATA, f"wp2_map_n{N}_{args.tvel}_obj{o}.npy"))]
    nobj = len(objs)
    print(f"[ablation] N={N} box={BOX} data={DATA} tags=({args.tdens},{args.tvel}) | objs: {objs}")
    res = {}
    for label in ("dens", "vel"):
        maps = []
        for o in objs:
            p = os.path.join(DATA, f"wp2_map_n{N}_{tag_of[label]}_obj{o}.npy")
            maps.append(np.squeeze(np.load(p)).reshape(N, N, N).astype(np.float64))
        k, r, ratio = pooled_rk([s_true[o] for o in objs], maps)
        res[label] = (k, r, ratio)
        print(f"[{label}:{tag_of[label]}] std(MAP)={np.mean([m.std() for m in maps]):.4f}")

    k = res["dens"][0]
    print(f"\n{'k':>8} {'r_dens':>8} {'r_vel':>8} {'Δr':>7} | "
          f"{'ratio_d':>8} {'ratio_v':>8}")
    for i in range(len(k)):
        rd, rv = res["dens"][1][i], res["vel"][1][i]
        print(f"{k[i]:8.4f} {rd:8.3f} {rv:8.3f} {rv-rd:+7.3f} | "
              f"{res['dens'][2][i]:8.3f} {res['vel'][2][i]:8.3f}")
    print("\nband summary  <r_IC> (and amplitude ratio):")
    for lo, hi, lbl in [(0, 0.05, "DEFICIT k<0.05"), (0.05, 0.15, "low 0.05-0.15"),
                        (0.15, 0.5, "mid 0.15-0.5"), (0.5, 5.0, "high k>0.5")]:
        m = (k >= lo) & (k < hi)
        if m.any():
            rd, rv = res["dens"][1][m].mean(), res["vel"][1][m].mean()
            ad, av = res["dens"][2][m].mean(), res["vel"][2][m].mean()
            print(f"  {lbl:14s} r: dens={rd:.3f} vel={rv:.3f} (Δ{rv-rd:+.3f}) | "
                  f"ratio: dens={ad:.3f} vel={av:.3f} (Δ{av-ad:+.3f})")

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].semilogx(k, res["dens"][1], "o-", ms=3, c="#3898EC", label="density-only")
    ax[0].semilogx(k, res["vel"][1], "s-", ms=3, c="#D97757", label="density + sparse v_los")
    ax[0].axhline(1, ls=":", c="gray"); ax[0].set_ylim(0, 1.05)
    ax[0].set_xlabel("k [h/Mpc]"); ax[0].set_ylabel(r"IC-space $r_{IC}(k)$")
    ax[0].set_title("Inverse reconstruction fidelity"); ax[0].legend(); ax[0].grid(alpha=.3, which="both")
    ax[1].semilogx(k, res["dens"][2], "o-", ms=3, c="#3898EC", label="density-only")
    ax[1].semilogx(k, res["vel"][2], "s-", ms=3, c="#D97757", label="density + sparse v_los")
    ax[1].axhline(1, ls=":", c="gray"); ax[1].set_ylim(0, 1.2)
    ax[1].set_xlabel("k [h/Mpc]"); ax[1].set_ylabel(r"$\sqrt{P_{MAP}/P_{true}}$")
    ax[1].set_title("IC amplitude recovery"); ax[1].legend(); ax[1].grid(alpha=.3, which="both")
    fig.suptitle(f"CIRCLE N={N} box={BOX:.0f} ablation: sparse galaxy v_los likelihood ({nobj} objects, MAP)", fontsize=13)
    fig.tight_layout()
    out = os.path.join(HERE, f"vel_ablation_n{N}_{args.tvel}.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    np.savez(os.path.join(HERE, f"vel_ablation_n{N}_{args.tvel}.npz"),
             k=k, r_dens=res["dens"][1], r_vel=res["vel"][1],
             ratio_dens=res["dens"][2], ratio_vel=res["vel"][2])
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
