#!/usr/bin/env python
"""Verify the Hoffman-Ribak claim: individual posterior SAMPLES are Gaussian
(S,K ~ 0) while the posterior MEAN is platykurtic (K~-0.23).

For a few objects draw n_samples individual s ~ p(s|d_obs) from the e1 score
net, compute delta_lin per sample, measure skewness & excess kurtosis, and
compare to the moments of the sample MEAN. GPU job (DDPM T=1000 + linear_modes).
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


def moments(x):
    x = np.asarray(x, np.float64).ravel(); x = x - x.mean(); s = x.std()
    return (x**3).mean()/s**3, (x**4).mean()/s**4 - 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--data", default="data128")
    ap.add_argument("--ckpt", default="score_n128_e1.eqx")
    ap.add_argument("--objs", default="0,2,8,11")
    ap.add_argument("--n_samples", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default="data128/wp2_sample_gauss_e1.npz")
    args = ap.parse_args()
    N, NCELL = args.N, args.N**3
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]}", flush=True)

    model, meta = load_model(args.ckpt)
    T = meta["T"]; dmu, dsd = meta["dmu"], meta["dsd"]
    betas, alphas, abars = make_schedule(T)
    conf, cosmo, _, _ = build_world(N)
    s_all, d_all, _, _, _ = load_test(args.data, NCELL)
    objs = [int(x) for x in args.objs.split(",")]
    print(f"[cfg] ckpt={args.ckpt} T={T} objs={objs} n_samples={args.n_samples}", flush=True)

    def dlin_moments(s_flat):
        s = jnp.asarray(np.asarray(s_flat, np.float64).reshape(N, N, N))
        d = np.asarray(linear_modes(s, cosmo, conf, real=True))
        return moments(d)

    @eqx.filter_jit
    def ddpm_step(model, S, d, t_idx, key):
        eps = jax.vmap(lambda s: model(s, d, t_idx.astype(jnp.float32)/T))(S)
        ab = abars[t_idx]; a = alphas[t_idx]; b = betas[t_idx]
        mean = (S - b/jnp.sqrt(1.0-ab)*eps)/jnp.sqrt(a)
        z = jax.random.normal(key, S.shape, dtype=jnp.float32)
        return mean + jnp.where(t_idx > 0, jnp.sqrt(b), 0.0)*z

    rows = []   # per (obj): list of per-sample (S,K); plus mean (S,K); plus s_true (S,K)
    samp_SK = {}; mean_SK = {}; true_SK = {}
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
        Sp = np.concatenate(S_list, 0)[:args.n_samples]    # (n_samples, NCELL)
        per = np.array([dlin_moments(Sp[j]) for j in range(Sp.shape[0])])  # (ns,2)
        mn = dlin_moments(Sp.mean(0))
        tr = dlin_moments(s_all[o])
        samp_SK[o] = per; mean_SK[o] = mn; true_SK[o] = tr
        print(f"[obj {o:2d}] per-sample S={per[:,0].mean():+.4f}±{per[:,0].std():.4f} "
              f"K={per[:,1].mean():+.4f}±{per[:,1].std():.4f} | "
              f"MEAN S={mn[0]:+.4f} K={mn[1]:+.4f} | true S={tr[0]:+.4f} K={tr[1]:+.4f}", flush=True)

    # pooled
    allper = np.concatenate([samp_SK[o] for o in objs], 0)
    allmean = np.array([mean_SK[o] for o in objs])
    alltrue = np.array([true_SK[o] for o in objs])
    print("\n==== POOLED (delta_lin 3rd/4th moments) ====")
    print(f"  individual SAMPLES : S={allper[:,0].mean():+.4f}±{allper[:,0].std():.4f}  "
          f"K={allper[:,1].mean():+.4f}±{allper[:,1].std():.4f}")
    print(f"  posterior MEAN     : S={allmean[:,0].mean():+.4f}±{allmean[:,0].std():.4f}  "
          f"K={allmean[:,1].mean():+.4f}±{allmean[:,1].std():.4f}")
    print(f"  true IC            : S={alltrue[:,0].mean():+.4f}±{alltrue[:,0].std():.4f}  "
          f"K={alltrue[:,1].mean():+.4f}±{alltrue[:,1].std():.4f}")
    print("  -> if SAMPLES K~0 but MEAN K~-0.23: confirms mean is the non-Gaussian object", flush=True)
    np.savez(args.out, objs=np.array(objs), samp_SK=allper, mean_SK=allmean, true_SK=alltrue)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
