#!/usr/bin/env python
"""Diagnose: does linear_modes() IC P(k) match linear theory? what is the offset?"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
from wp2_hybrid_scalable import build_world, load_test
from pmwd import linear_modes, linear_power, growth

N = 128; NCELL = N**3; BOX = N*4.0
conf, cosmo, _, _ = build_world(N)
print("conf a_start/a_stop:", float(conf.a_start), float(conf.a_stop),
      " a_nbody[0]:", float(np.asarray(conf.a_nbody).ravel()[0]),
      " a_nbody[-1]:", float(np.asarray(conf.a_nbody).ravel()[-1]))

dx = BOX/N
kx = 2*np.pi*np.fft.fftfreq(N, d=dx); kz = 2*np.pi*np.fft.rfftfreq(N, d=dx)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
kk = np.sqrt(KX**2+KY**2+KZ**2); kf = 2*np.pi/BOX; kny = np.pi/dx
bins = np.arange(0.5*kf, kny, kf); m = kk > 0
idx = np.digitize(kk[m], bins); V = BOX**3; cv = dx**3

def pk(d):
    f = np.fft.rfftn(d)*cv; P = (np.abs(f)**2)/V
    kc, p = [], []
    for b in range(1, len(bins)):
        sel = idx == b
        if sel.sum() < 1: continue
        kc.append(kk[m][sel].mean()); p.append(P[m][sel].mean())
    return np.array(kc), np.array(p)

# (A) measured P(k) of true IC fields (avg over 12 objects)
s_true_all, _, _, _, _ = load_test("data128", NCELL)
Pm = []
for o in range(12):
    d = np.asarray(linear_modes(jnp.asarray(s_true_all[o].reshape(N,N,N)),
                                cosmo, conf, real=True))
    kc, p = pk(d); Pm.append(p)
Pm = np.array(Pm).mean(0)

# (B) theory at several scale factors
Pl1 = np.asarray(linear_power(jnp.asarray(kc), 1.0, cosmo, conf))
Pla0 = np.asarray(linear_power(jnp.asarray(kc), float(conf.a_start), cosmo, conf))

# growth factors
D1 = float(growth(jnp.asarray(1.0), cosmo, conf))
Da0 = float(growth(jnp.asarray(float(conf.a_start)), cosmo, conf))
print(f"\ngrowth D(a=1)={D1:.4f}  D(a_start={float(conf.a_start)})={Da0:.4f}  (D1/Da0)^2={(D1/Da0)**2:.3f}")

# (C) ratios
r1 = Pm/Pl1
print(f"\n{'k':>8} {'P_meas':>11} {'P_lin(a=1)':>12} {'meas/lin(a=1)':>14}")
for i in range(0, len(kc), max(1, len(kc)//15)):
    print(f"{kc[i]:8.4f} {Pm[i]:11.2f} {Pl1[i]:12.2f} {r1[i]:14.3f}")
print(f"\nmeas/lin(a=1):  median={np.median(r1):.3f}  mean={r1.mean():.3f}  "
      f"std={r1.std():.3f}  (k-flat? -> convention; k-tilted? -> bug)")
# is the offset == growth ratio to some a?
print(f"  sqrt(median ratio) = {np.sqrt(np.median(r1)):.3f}  "
      f"(if == D(a)/D(a=1) for some a, the field is just normalized at that a)")
