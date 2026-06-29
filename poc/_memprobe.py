import os, sys, glob, time
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
from pmwd import (Configuration, SimpleLCDM, boltzmann,
                  linear_modes, lpt, nbody, scatter)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
data = sys.argv[2] if len(sys.argv) > 2 else "./data128"
NCELL = N**3
conf = Configuration(ptcl_spacing=4.0, ptcl_grid_shape=(N,)*3, mesh_shape=1,
                     float_dtype=jnp.float64)
cosmo = boltzmann(SimpleLCDM(conf), conf)


def fwd(s):
    lin = linear_modes(s.reshape(N, N, N), cosmo, conf)
    p, o = lpt(lin, cosmo, conf); p, o = nbody(p, o, cosmo, conf)
    return scatter(p, conf).reshape(-1)


f = sorted(glob.glob(os.path.join(data, "test", "shard_*.npz")))[0]
z = np.load(f)
d_obs = jnp.asarray(z["d_obs"].astype(np.float64).reshape(-1, NCELL)[0])
sig2 = float(z["sigma"].astype(np.float64).reshape(-1)[0]) ** 2


def nlp(s):
    d = fwd(s)
    return 0.5 / sig2 * jnp.sum((d - d_obs)**2) + 0.5 * jnp.sum(s**2)


g = jax.jit(jax.grad(nlp))
s0 = jnp.zeros(NCELL)
t = time.time(); g(s0).block_until_ready(); tc = time.time() - t
t = time.time(); [g(s0 + 0.01*i).block_until_ready() for i in range(3)]
tg = (time.time() - t) / 3
peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1024**3
dev = jax.devices()[0]
print(f"[memprobe N={N}] dev={dev} grad: compile={tc:.1f}s per-grad={tg:.2f}s "
      f"PEAK_GPU={peak:.1f}GiB")
