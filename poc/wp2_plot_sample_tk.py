#!/usr/bin/env python
"""Plot sample-vs-mean transfer T(k) and cross-corr r(k) from wp2_sample_pk.
Two-panel PDF -> overleaf_project/fig_sample_transfer.pdf, and prints the
numbers needed to fill the paper placeholders.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/kjhan/BACKUP/CIRCLE/overleaf_project"
d = np.load("data128/wp2_sample_pk_e1.npz")
k = d["kcen"]
Pt, Pm, Ps = d["P_true"], d["P_mean"], d["P_samp"]      # (nobj, nbin)
rm, rs = d["r_mean"], d["r_samp"]
nobj = Pt.shape[0]
sem = lambda a: a.std(0)/np.sqrt(nobj)

Tm = np.sqrt(Pm/Pt); Ts = np.sqrt(Ps/Pt)               # per-obj transfer

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
m, s = Tm.mean(0), sem(Tm); ax[0].fill_between(k, m-s, m+s, color="C3", alpha=.25)
ax[0].plot(k, m, "C3-s", ms=3, label="posterior mean")
m, s = Ts.mean(0), sem(Ts); ax[0].fill_between(k, m-s, m+s, color="C2", alpha=.25)
ax[0].plot(k, m, "C2-o", ms=3, label="posterior samples")
ax[0].axhline(1.0, ls="--", c="k", lw=1)
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[0].set_ylabel(r"transfer $T(k)=\sqrt{P/P_{\rm true}}$")
ax[0].set_title("(a) small-scale power restored by samples")
ax[0].legend(); ax[0].grid(alpha=.3, which="both"); ax[0].set_ylim(0, 1.3)

m, s = rm.mean(0), sem(rm); ax[1].fill_between(k, m-s, m+s, color="C3", alpha=.25)
ax[1].plot(k, m, "C3-s", ms=3, label="posterior mean")
m, s = rs.mean(0), sem(rs); ax[1].fill_between(k, m-s, m+s, color="C2", alpha=.25)
ax[1].plot(k, m, "C2-o", ms=3, label="posterior samples")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
ax[1].set_ylabel(r"cross-correlation $r(k)$ with truth")
ax[1].set_title("(b) information ceiling unchanged (random phases)")
ax[1].legend(); ax[1].grid(alpha=.3, which="both"); ax[1].set_ylim(0, 1.05)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_sample_transfer.pdf"); plt.close(fig)
print("saved fig_sample_transfer.pdf")

# numbers for paper placeholders (high-k = last 4 bins, low-k = first 4 bins)
print("\n=== fill paper placeholders ===")
print("T_mean  high-k = %.2f" % Tm.mean(0)[-4:].mean())
print("T_samp  high-k = %.2f" % Ts.mean(0)[-4:].mean())
print("T_samp  all-band mean = %.2f (min %.2f max %.2f)"
      % (Ts.mean(0).mean(), Ts.mean(0).min(), Ts.mean(0).max()))
print("r low-k  = %.2f (mean) / %.2f (samp)" % (rm.mean(0)[:4].mean(), rs.mean(0)[:4].mean()))
print("r high-k = %.2f (mean) / %.2f (samp)" % (rm.mean(0)[-4:].mean(), rs.mean(0)[-4:].mean()))
print("max |r_samp - r_mean| over k = %.3f" % np.abs(rs.mean(0)-rm.mean(0)).max())
