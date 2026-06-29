#!/usr/bin/env python
"""CIRCLE WP7/WP-data PoC — multi-GPU ensemble scaling.

pmwd's PM core is single-device, but the dominant CIRCLE workload is generating
10^3-10^4 *independent* (s, d) realizations to train the amortized posterior --
embarrassingly parallel across GPUs. We pmap the forward+adjoint over independent
seeds and measure throughput (realizations/s) and parallel efficiency for
1, 2, 4, ... GPUs. This is the realistic multi-GPU scaling target for D7.1.
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "0")

import time
import jax
import jax.numpy as jnp
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  white_noise, linear_modes, lpt, nbody, scatter)

GRID = int(os.environ.get("CIRCLE_GRID", "64"))
STEPS = int(os.environ.get("CIRCLE_STEPS", "5"))   # ensemble batches per device

devices = jax.devices()
ndev = len(devices)
print(f"[env] jax {jax.__version__}  {ndev} device(s): {[str(d) for d in devices]}")
print(f"[cfg] grid={GRID}^3  steps={STEPS}  (per-device realizations = {STEPS})")

conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(GRID,) * 3, mesh_shape=1)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def per_sim(seed):
    """One independent realization: white noise -> forward -> adjoint grad norm."""
    def loss(m):
        lin = linear_modes(m, cosmo, conf)
        ptcl, obs = lpt(lin, cosmo, conf)
        ptcl, obs = nbody(ptcl, obs, cosmo, conf)
        return 0.5 * jnp.sum(scatter(ptcl, conf) ** 2)

    modes = white_noise(seed, conf, real=True)
    g = jax.grad(loss)(modes)
    return jnp.sum(g ** 2)


def bench(n):
    devs = devices[:n]
    pf = jax.pmap(per_sim, devices=devs)
    base = jnp.arange(n, dtype=jnp.uint32)
    jax.block_until_ready(pf(base))               # compile + warmup
    t = time.time()
    for s in range(STEPS):
        out = pf(base + jnp.uint32(s * n))
    jax.block_until_ready(out)
    elapsed = time.time() - t
    return (n * STEPS) / elapsed                   # realizations / second


ns = [n for n in (1, 2, 4, 8) if n <= ndev]
print(f"\n{'GPUs':>5} | {'throughput (sims/s)':>20} | {'speedup':>8} | {'efficiency':>11}")
print("-" * 56)
base_tp = None
for n in ns:
    tp = bench(n)
    if base_tp is None:
        base_tp = tp
    speedup = tp / base_tp
    eff = speedup / n
    print(f"{n:>5} | {tp:>20.3f} | {speedup:>7.2f}x | {eff*100:>9.1f}%")
print("-" * 56)
print("[note] ensemble (data-parallel) scaling of independent training realizations.")
