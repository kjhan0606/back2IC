"""Sparse galaxy line-of-sight peculiar-velocity observable for CIRCLE.

REALISM FIX (user, 2026-06-13): real surveys do NOT measure v_los in every cell
-- only at GALAXIES that have a distance indicator (Tully-Fisher, Fundamental
Plane, SNe Ia, TRGB). So the observable is a SPARSE, biased-tracer set of radial
velocities, NOT a field. (The earlier full-field momentum-density version was
discarded as unphysical.)

ONE implementation, shared by BOTH the mock generator (wp2_gen_data.py) and the
inference likelihood (wp2_hybrid_scalable.py) -- the generator==inference
principle.

Model (PoC: density-weighted bias, real-space, homoscedastic noise):
  - galaxies = a subset of the z=0 particles, selected with probability
    proportional to local density^bias  (biased tracer: many in clusters, few
    in voids). The selection is a Lagrangian INDEX set `gidx`; because the mock
    and the inference share the same pmwd forward (same particle ordering), the
    inference can follow the SAME particles.
  - observed position x_g = particle z=0 position (real-space, fixed data).
  - observer at box centre x0; rhat_g = (x_g - x0)/(|x_g - x0| + eps).
  - v_los_g = v_p . rhat_g  for the galaxy's particle.
  - v_obs_g = v_los_g + sigma_v * noise,  sigma_v = noise_frac_v * std(v_los).

Likelihood term (added in inference):  0.5/sigma_v^2 * sum_g (v_pred_g - v_obs_g)^2
where v_pred_g = ptcl.vel[gidx] . rhat_g is differentiable in s (velocities
depend on s; rhat is fixed data). rhat held at the observed position is exactly
how peculiar-velocity surveys work: distances/positions are fixed by the
distance indicator, only the velocity field is compared.

Why sparse still helps the LARGE scales we target: v(k) ~ (1/k) delta is a
large-scale integral quantity, so even sparse tracers pin the bulk flow / tidal
field (the basis of Cosmicflows / 2M++ / BORG peculiar-velocity cosmology).
"""
import numpy as np
import jax.numpy as jnp
from pmwd import scatter


def select_galaxies(ptcl, conf, d_field, n_gal, seed, bias=1.5):
    """Pick n_gal Lagrangian particle indices, prob ~ local_density^bias.

    ptcl    : pmwd Particles after nbody
    d_field : (N,N,N) density from scatter(ptcl, conf) (mean ~ 1 = 1+delta)
    returns : (gidx int64 (n_gal,), xg float64 (n_gal,3)) -- index set + obs positions
    Selection is a one-time numpy op at mock-generation; not differentiated.
    """
    pos = np.asarray(ptcl.pos())                       # (Np,3) in [0, box)
    N = d_field.shape[0]
    cs = float(conf.cell_size)
    cell = np.minimum((pos / cs).astype(int), N - 1)   # nearest cell per particle
    dloc = np.asarray(d_field)[cell[:, 0], cell[:, 1], cell[:, 2]]  # local 1+delta
    w = np.clip(dloc, 0.0, None) ** bias
    w = w / w.sum()
    rng = np.random.default_rng(int(seed))
    gidx = rng.choice(pos.shape[0], size=n_gal, replace=False, p=w)
    return gidx.astype(np.int64), pos[gidx]


def predict_vlos(ptcl, gidx, xg, conf, eps_frac=0.5):
    """Differentiable predicted radial velocity at the galaxy particles.

    gidx : (n_gal,) Lagrangian indices (data, fixed)
    xg   : (n_gal,3) observed positions (data, fixed) -> rhat is constant
    returns: (n_gal,) v_pred = vel[gidx] . rhat   (differentiable in s via vel)
    """
    x0 = jnp.asarray(conf.box_size) / 2.0
    r = jnp.asarray(xg) - x0
    rn = jnp.sqrt(jnp.sum(r * r, axis=1, keepdims=True)) + eps_frac * conf.cell_size
    rhat = r / rn                                      # (n_gal,3) constant
    vg = ptcl.vel[jnp.asarray(gidx)]                   # (n_gal,3) depends on s
    return jnp.sum(vg * rhat, axis=1)


def velocity_potential(ptcl, conf, N, rho_floor_frac=1e-3):
    """Full-grid velocity potential Phi from the mass-weighted velocity field.

    POTENTIAL observable (user, 2026-06-21): unlike the sparse v_los tracer, this
    is the FULL 3D z=0 velocity potential -- derived from peculiar velocity, not
    Poisson of the density. Phi ~ delta/k^2 is even more low-k weighted than
    v ~ delta/k AND nearly linear in the IC (the 1/k^2 suppresses the nonlinear
    high-k), so the s->Phi forward is well-conditioned -- the property that should
    help the low-k modes that under-converge with density alone.

    Chain (mass-weighted velocity -> divergence -> Poisson), all differentiable:
      rho   = scatter(ptcl)                  count/density field (mean ~1, weight 1)
      mom_i = scatter(ptcl, val=vel_i)       momentum density
      v_i   = mom_i / (rho + floor)          mass-weighted velocity (empty cell->0)
      theta(k) = i k.v(k)                    velocity divergence in Fourier
      Phi(k)   = -theta(k)/k^2,  Phi(0)=0    velocity potential

    Returns (N,N,N) real field; differentiable in s via ptcl (pos + vel).
    """
    rho = scatter(ptcl, conf)                          # (N,N,N), mean ~1
    vel = ptcl.vel                                     # (Np,3)
    floor = rho_floor_frac * jnp.mean(rho)
    mom = [scatter(ptcl, conf, val=vel[:, i]) for i in range(3)]
    vfield = [mom[i] / (rho + floor) for i in range(3)] # mass-weighted velocity
    cs = float(conf.cell_size)
    k1 = 2 * jnp.pi * jnp.fft.fftfreq(N, d=cs)
    KX, KY, KZ = jnp.meshgrid(k1, k1, k1, indexing="ij")
    k2 = KX ** 2 + KY ** 2 + KZ ** 2
    k2 = k2.at[0, 0, 0].set(1.0)                        # avoid /0 (DC zeroed below)
    theta_k = 1j * (KX * jnp.fft.fftn(vfield[0])
                    + KY * jnp.fft.fftn(vfield[1])
                    + KZ * jnp.fft.fftn(vfield[2]))     # div v in k-space
    phi_k = -theta_k / k2
    phi_k = phi_k.at[0, 0, 0].set(0.0)
    return jnp.fft.ifftn(phi_k).real
