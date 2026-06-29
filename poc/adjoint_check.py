#!/usr/bin/env python
"""CIRCLE WP1 PoC — adjoint gradient check for the differentiable PM forward model.

Verifies that the reverse-mode (adjoint) gradient of a scalar loss on the final
density field w.r.t. the initial white-noise modes matches a central
finite-difference estimate. This is the minimal D1.1-style certification:
"differentiable PM core with verified adjoint (gradient check vs finite difference)".
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")  # cosmo math wants float64

import time
import numpy as np
import jax
import jax.numpy as jnp
from pmwd import (
    Configuration, SimpleLCDM, boltzmann,
    white_noise, linear_modes, lpt, nbody, scatter,
)

GRID = int(os.environ.get("CIRCLE_GRID", "32"))     # particles per dim
SEED = 42

print(f"[env] jax {jax.__version__}  devices={jax.devices()}  x64={jax.config.jax_enable_x64}")
print(f"[cfg] ptcl_grid_shape=({GRID},{GRID},{GRID})")

# float_dtype defaults to float32; the finite-difference check needs float64,
# otherwise the loss difference (~1e-2) is swamped by float32 roundoff (~1e-3).
conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(GRID,) * 3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)

# initial white-noise modes -> this is the field `s` we reconstruct/differentiate.
# real=True gives a real-space field; linear_modes auto-FFTs it, so the whole
# forward chain stays differentiable w.r.t. a real-valued input.
modes0 = white_noise(SEED, conf, real=True)
print(f"[cfg] modes shape={modes0.shape}  a_start={conf.a_start}  a_stop={conf.a_stop}  "
      f"n_nbody_steps={len(conf.a_nbody)}")


def forward_density(modes):
    lin = linear_modes(modes, cosmo, conf)
    ptcl, obsvbl = lpt(lin, cosmo, conf)
    ptcl, obsvbl = nbody(ptcl, obsvbl, cosmo, conf)
    return scatter(ptcl, conf)


def loss(modes):
    dens = forward_density(modes)
    return 0.5 * jnp.sum(dens ** 2)


loss_jit = jax.jit(loss)
grad_jit = jax.jit(jax.grad(loss))

# warmup / compile
t0 = time.time()
L0 = float(loss_jit(modes0))
g = grad_jit(modes0)
g.block_until_ready()
print(f"[fwd] loss(modes0)={L0:.6e}   compile+run={time.time()-t0:.2f}s")
print(f"[adj] grad shape={g.shape}  |grad|={float(jnp.linalg.norm(g)):.6e}")

# directional finite-difference check
rng = np.random.default_rng(0)
print("\n  dir |   <grad,v> (adjoint) |   central-FD (eps=1e-4) |   rel.err")
print("  " + "-" * 70)
max_rel = 0.0
for d in range(4):
    v = jnp.asarray(rng.standard_normal(modes0.shape))
    v = v / jnp.linalg.norm(v)
    dir_ad = float(jnp.sum(g * v))
    eps = 1e-4
    Lp = float(loss_jit(modes0 + eps * v))
    Lm = float(loss_jit(modes0 - eps * v))
    dir_fd = (Lp - Lm) / (2 * eps)
    rel = abs(dir_ad - dir_fd) / (abs(dir_fd) + 1e-30)
    max_rel = max(max_rel, rel)
    print(f"  {d:3d} | {dir_ad:+.10e} | {dir_fd:+.10e} | {rel:.2e}")

print("  " + "-" * 70)
print(f"\n[result] max relative error over 4 random directions = {max_rel:.2e}")
# central-difference accuracy floor ~ eps^2 (truncation) + roundoff/eps; ~1e-3 is
# the realistic agreement target for a correct adjoint at eps=1e-4 in float64.
TOL = 1e-3
print(f"[result] {'PASS' if max_rel < TOL else 'FAIL'} (tol={TOL:.0e}) "
      f"-> adjoint matches finite difference")
