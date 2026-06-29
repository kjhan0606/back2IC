#!/usr/bin/env python
"""Quantify that posterior SAMPLES restore the high-k power the posterior MEAN
loses (Wiener smoothing), while leaving the cross-correlation r(k) unchanged.

For a few objects draw n_samples individual s ~ p(s|d_obs) from the e1 score net,
form delta_lin per sample, and measure spherically-averaged:
  P_true(k), P_mean(k), <P_sample(k)>,
  cross r(k) of (mean,true) and (sample,true).
Then transfer T_X(k)=sqrt(P_X/P_true).

Expected (the point):
  T_mean(k) -> ~0.58 at high-k  (under-power, Wiener-smoothed mean)
  T_sample(k) -> ~1 across k     (full variance restored, random unconstrained phases)
  r_sample(k) ~= r_mean(k)       (added high-k variance is random-phase -> r unchanged;
                                   r(k) is the information ceiling)
GPU job (DDPM T=1000 + linear_modes). Saves data128/wp2_sample_pk_e1.npz.
"""
import os, argparse, pickle
os.environ.setdefault("JAX_ENABLE_X64", "1")
import numpy as np
import jax, jax.numpy as jnp
import equinox as eqx
from wp2_hybrid_scalable import build_world, load_test     # enables x64
from wp2_score import UNet3D, make_schedule
from pmwd import linear_modes
jax.config.update("jax_enable_x64", True)


def load_model(ckpt):
    with open(ckpt, "rb") as fh:
        meta = pickle.load(fh)
        model = UNet3D(C=meta["C"], key=jax.random.PRNGKey(0))
        model = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if eqx.is_array(x)
            and jnp.issubdtype(x.dtype, jnp.floating) else x, model)
        model = eqx.tree_deserialise_leaves(fh, model)
    return model, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--data", default="data128")
    ap.add_argument("--ckpt", default="score_n128_e1.eqx")
    ap.add_argument("--objs", default="0,2,8,11")
    ap.add_argument("--n_samples", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--nbin", type=int, default=24)
    ap.add_argument("--out", default="data128/wp2_sample_pk_e1.npz")
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    BOX = N*4.0
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]}", flush=True)

    model, meta = load_model(args.ckpt)
    T = meta["T"]; dmu, dsd = meta["dmu"], meta["dsd"]
    betas, alphas, abars = make_schedule(T)
    conf, cosmo, _, _ = build_world(N)
    s_all, d_all, _, _, _ = load_test(args.data, NCELL)
    objs = [int(x) for x in args.objs.split(",")]
    print(f"[cfg] ckpt={args.ckpt} T={T} objs={objs} n_samples={args.n_samples}", flush=True)

    # k-bin geometry (full-grid magnitudes, linear bins)
    kf = 2*np.pi/BOX; kny = np.pi*N/BOX
    kx = 2*np.pi*np.fft.fftfreq(N, d=BOX/N)
    KX, KY, KZ = np.meshgrid(kx, kx, kx, indexing="ij")
    kmag = np.sqrt(KX**2+KY**2+KZ**2).ravel()
    edges = np.linspace(kf*0.5, kny, args.nbin+1)
    which = np.digitize(kmag, edges) - 1
    valid = (which >= 0) & (which < args.nbin)
    kcen = 0.5*(edges[1:]+edges[:-1])
    cnt = np.bincount(which[valid], minlength=args.nbin).astype(float)

    def dlin_k(s_flat):
        s = jnp.asarray(np.asarray(s_flat, np.float64).reshape(N, N, N))
        d = np.asarray(linear_modes(s, cosmo, conf, real=True))
        return np.fft.fftn(d).ravel()

    def binsum(vals):
        out = np.zeros(args.nbin)
        np.add.at(out, which[valid], vals[valid])
        return out/np.maximum(cnt, 1)

    def autop(fk):
        return binsum((fk*np.conj(fk)).real)

    def crossr(fa, fb):
        pa = binsum((fa*np.conj(fa)).real); pb = binsum((fb*np.conj(fb)).real)
        px = binsum((fa*np.conj(fb)).real)
        return px/np.sqrt(np.maximum(pa*pb, 1e-300))

    @eqx.filter_jit
    def ddpm_step(model, S, d, t_idx, key):
        eps = jax.vmap(lambda s: model(s, d, t_idx.astype(jnp.float32)/T))(S)
        ab = abars[t_idx]; a = alphas[t_idx]; b = betas[t_idx]
        mean = (S - b/jnp.sqrt(1.0-ab)*eps)/jnp.sqrt(a)
        z = jax.random.normal(key, S.shape, dtype=jnp.float32)
        return mean + jnp.where(t_idx > 0, jnp.sqrt(b), 0.0)*z

    Pt_l, Pm_l, Ps_l, rm_l, rs_l = [], [], [], [], []
    for o in objs:
        d = jnp.asarray((d_all[o].astype(np.float32).reshape(N, N, N) - dmu)/dsd)
        key = jax.random.PRNGKey(1000 + o)
        S_list = []; done = 0
        while done < args.n_samples:
            b = min(args.batch, args.n_samples - done)
            key, k0 = jax.random.split(key)
            S = jax.random.normal(k0, (b, N, N, N), dtype=jnp.float32)
            for t in range(T-1, -1, -1):
                key, kt = jax.random.split(key)
                S = ddpm_step(model, S, d, jnp.array(t), kt)
            S_list.append(np.asarray(S).reshape(b, -1)); done += b
        Sp = np.concatenate(S_list, 0)[:args.n_samples]

        ft = dlin_k(s_all[o])                      # true
        fm = dlin_k(Sp.mean(0))                    # posterior mean
        fs = [dlin_k(Sp[j]) for j in range(Sp.shape[0])]  # samples
        Pt = autop(ft); Pm = autop(fm)
        Ps = np.mean([autop(f) for f in fs], 0)
        rm = crossr(fm, ft)
        rs = np.mean([crossr(f, ft) for f in fs], 0)
        Pt_l.append(Pt); Pm_l.append(Pm); Ps_l.append(Ps); rm_l.append(rm); rs_l.append(rs)
        Tm = np.sqrt(Pm/Pt); Ts = np.sqrt(Ps/Pt)
        print(f"[obj {o:2d}] T_mean hi-k={Tm[-4:].mean():.3f} T_samp hi-k={Ts[-4:].mean():.3f}"
              f" | r_mean hi-k={rm[-4:].mean():.3f} r_samp hi-k={rs[-4:].mean():.3f}", flush=True)

    Pt = np.array(Pt_l); Pm = np.array(Pm_l); Ps = np.array(Ps_l)
    rm = np.array(rm_l); rs = np.array(rs_l)
    np.savez(args.out, kcen=kcen, objs=np.array(objs),
             P_true=Pt, P_mean=Pm, P_samp=Ps, r_mean=rm, r_samp=rs)
    Tm = np.sqrt(Pm/Pt).mean(0); Ts = np.sqrt(Ps/Pt).mean(0)
    print("\n==== POOLED transfer / cross-corr (delta_lin) ====")
    print(" k        :", np.array2string(kcen, precision=3, max_line_width=200))
    print(" T_mean   :", np.array2string(Tm, precision=3, max_line_width=200))
    print(" T_sample :", np.array2string(Ts, precision=3, max_line_width=200))
    print(" r_mean   :", np.array2string(rm.mean(0), precision=3, max_line_width=200))
    print(" r_sample :", np.array2string(rs.mean(0), precision=3, max_line_width=200))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
