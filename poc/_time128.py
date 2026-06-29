import os; os.environ["JAX_ENABLE_X64"] = "1"
import time, numpy as np, jax, jax.numpy as jnp
from pmwd import Configuration, SimpleLCDM, boltzmann, linear_modes, lpt, nbody, scatter
print("dev", jax.devices()[0])
for N in (64, 128):
    conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,)*3, mesh_shape=1,
                         float_dtype=jnp.float64)
    cosmo = boltzmann(SimpleLCDM(conf), conf)
    def fwd(s):
        lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
        p, o = lpt(lin, cosmo, conf); p, o = nbody(p, o, cosmo, conf)
        return scatter(p, conf)
    f = jax.jit(fwd); s = jnp.zeros(N**3)
    t = time.time(); f(s).block_until_ready(); tc = time.time() - t
    t = time.time(); [f(s + 0.01*i).block_until_ready() for i in range(3)]
    tr = (time.time() - t) / 3
    print(f"N={N}: compile={tc:.1f}s  per-forward={tr:.2f}s  field={N**3*4/1e6:.1f}MB")
