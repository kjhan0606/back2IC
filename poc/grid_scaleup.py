#!/usr/bin/env python
"""CIRCLE WP1/WP7 PoC — single-GPU grid scale-up.

Measures forward and forward+adjoint cost (time + peak GPU memory) of the
differentiable PM model as the particle grid grows. pmwd's PM core is
single-device (no built-in spatial decomposition), so this characterizes the
per-GPU capacity ceiling. Uses float32 (the production training dtype).
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "0")  # production/training dtype

import time, gc
import jax
import jax.numpy as jnp
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  white_noise, linear_modes, lpt, nbody, scatter)

GRIDS = [int(x) for x in os.environ.get("CIRCLE_GRIDS", "32,64,128,256").split(",")]
REPS = 3

dev = jax.devices()[0]
print(f"[env] jax {jax.__version__}  device={dev}  x64={jax.config.jax_enable_x64}")


def build(grid):
    conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(grid,) * 3, mesh_shape=1)
    cosmo = boltzmann(SimpleLCDM(conf), conf)
    modes = white_noise(0, conf, real=True)

    def loss(m):
        lin = linear_modes(m, cosmo, conf)
        ptcl, obs = lpt(lin, cosmo, conf)
        ptcl, obs = nbody(ptcl, obs, cosmo, conf)
        return 0.5 * jnp.sum(scatter(ptcl, conf) ** 2)

    return modes, jax.jit(loss), jax.jit(jax.grad(loss))


def timed(fn, x, reps=REPS):
    out = fn(x); jax.block_until_ready(out)        # compile
    t = time.time()
    for _ in range(reps):
        out = fn(x); jax.block_until_ready(out)
    return (time.time() - t) / reps


def peak_mb():
    try:
        return dev.memory_stats()["peak_bytes_in_use"] / 1024**2
    except Exception:
        return float("nan")


print(f"\n{'grid':>6} | {'particles':>11} | {'fwd (s)':>9} | {'fwd+grad (s)':>12} | {'peak mem (MB)':>13}")
print("-" * 70)
for g in GRIDS:
    npart = g ** 3
    try:
        modes, fwd, gradf = build(g)
        t_fwd = timed(fwd, modes)
        t_grad = timed(gradf, modes)
        print(f"{g:>6} | {npart:>11,} | {t_fwd:>9.3f} | {t_grad:>12.3f} | {peak_mb():>13.0f}")
    except Exception as e:
        msg = str(e).splitlines()[0][:50]
        print(f"{g:>6} | {npart:>11,} | {'OOM/ERR':>9} | {'-':>12} | {'-':>13}  ({msg})")
    gc.collect()
print("-" * 70)
print("[note] 64 nbody steps, reverse-time adjoint (low-memory by design).")
