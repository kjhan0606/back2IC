#!/usr/bin/env python
"""CIRCLE WP2 Phase 2 -- amortized conditional diffusion (score net) for IC posterior.

Annealed Langevin (wp2_anneal.py) already SOLVES the N=128 low-k over-confidence, but it
runs a fresh ~2000-step pmwd chain per sample (~10-18h/object at N=128). Phase 2 learns an
AMORTIZED conditional diffusion model eps_theta(s_t, t | d_obs) once, then samples the
posterior p(s_IC | d_obs) with NO pmwd at inference -> fast, and scales to N=256+.

Setup: IC field s ~ N(0,I); training pairs (s_0, d_obs) with d_obs = density(s_0)+noise
from wp2_gen_data.py. Standard DDPM: s_t = sqrt(abar_t) s_0 + sqrt(1-abar_t) eps; the net
predicts eps from (s_t, d_obs, t); loss = ||eps_theta - eps||^2. Conditioning = concat d_obs
as an input channel. Reverse DDPM ancestral sampling conditioned on a test d_obs gives
posterior samples; we check calibration with the same basis-projected z-score as the MCMC.

modes:
  --mode train   : train the score net on data{N}_train/{train,val}, checkpoint .eqx
  --mode sample  : load ckpt, sample posterior for test objects, write wp2_diff_n{N}_{tag}.npz
"""
import os
os.environ["JAX_ENABLE_X64"] = "0"   # NN trains in float32

import glob, time, argparse, pickle
import numpy as np
import jax, jax.numpy as jnp
import equinox as eqx
import optax

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------- diffusion schedule ----------------
def make_schedule(T, beta_min=1e-4, beta_max=2e-2):
    betas = np.linspace(beta_min, beta_max, T, dtype=np.float64)
    abars = np.cumprod(1.0 - betas)
    return (jnp.asarray(betas, jnp.float32), jnp.asarray(1.0 - betas, jnp.float32),
            jnp.asarray(abars, jnp.float32))


# ---------------- 3D conditional U-Net (equinox) ----------------
def sinusoidal(t, dim):
    half = dim // 2
    freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(half) / (half - 1))
    a = t * freqs
    return jnp.concatenate([jnp.sin(a), jnp.cos(a)])


class Block(eqx.Module):
    c1: eqx.nn.Conv3d
    c2: eqx.nn.Conv3d
    n1: eqx.nn.GroupNorm
    n2: eqx.nn.GroupNorm
    temb: eqx.nn.Linear

    def __init__(self, cin, cout, tdim, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.c1 = eqx.nn.Conv3d(cin, cout, 3, padding=1, key=k1)
        self.c2 = eqx.nn.Conv3d(cout, cout, 3, padding=1, key=k2)
        g = min(8, cout)
        self.n1 = eqx.nn.GroupNorm(g, cout); self.n2 = eqx.nn.GroupNorm(g, cout)
        self.temb = eqx.nn.Linear(tdim, cout, key=k3)

    def __call__(self, x, t):
        h = jax.nn.silu(self.n1(self.c1(x)))
        h = h + self.temb(t)[:, None, None, None]
        h = jax.nn.silu(self.n2(self.c2(h)))
        return h


class UNet3D(eqx.Module):
    inb: Block
    d1: Block
    d2: Block
    mid: Block
    u2: Block
    u1: Block
    out: eqx.nn.Conv3d
    tmlp1: eqx.nn.Linear
    tmlp2: eqx.nn.Linear
    tdim: int = eqx.field(static=True)

    def __init__(self, C=32, tdim=128, key=None):
        ks = jax.random.split(key, 9)
        self.tdim = tdim
        self.tmlp1 = eqx.nn.Linear(tdim, tdim, key=ks[0])
        self.tmlp2 = eqx.nn.Linear(tdim, tdim, key=ks[1])
        self.inb = Block(2, C, tdim, ks[2])        # 2 channels: s_t + d_obs
        self.d1 = Block(C, 2 * C, tdim, ks[3])
        self.d2 = Block(2 * C, 4 * C, tdim, ks[4])
        self.mid = Block(4 * C, 4 * C, tdim, ks[5])
        self.u2 = Block(4 * C + 2 * C, 2 * C, tdim, ks[6])
        self.u1 = Block(2 * C + C, C, tdim, ks[7])
        self.out = eqx.nn.Conv3d(C, 1, 1, key=ks[8])

    def __call__(self, s_t, d_obs, t):
        # s_t, d_obs: (N,N,N); t: scalar in [0,1]
        temb = sinusoidal(t, self.tdim)
        temb = jax.nn.silu(self.tmlp1(temb)); temb = self.tmlp2(temb)
        x = jnp.stack([s_t, d_obs], 0)             # (2,N,N,N)
        h0 = self.inb(x, temb)                      # (C,N,N,N)
        h1 = self.d1(self._down(h0), temb)         # (2C,N/2)
        h2 = self.d2(self._down(h1), temb)         # (4C,N/4)
        m = self.mid(h2, temb)
        u2 = self.u2(jnp.concatenate([self._up(m), h1], 0), temb)
        u1 = self.u1(jnp.concatenate([self._up(u2), h0], 0), temb)
        return self.out(u1)[0]                      # (N,N,N)

    @staticmethod
    def _down(x):
        return eqx.nn.MaxPool3d(2, 2)(x)

    @staticmethod
    def _up(x):
        c, a, b, d = x.shape
        return jax.image.resize(x, (c, a * 2, b * 2, d * 2), method="nearest")


# ---------------- data ----------------
def load_split(data_dir, split, N):
    # two-pass preallocate-and-fill: avoids the ~2x host-RAM peak of np.concatenate over a
    # list (critical at N=128 where the full train set is hundreds of GB).
    fs = sorted(glob.glob(os.path.join(data_dir, split, "shard_*.npz")))
    sizes = []
    for f in fs:
        with np.load(f) as z:
            sizes.append(int(z["s"].shape[0]))
    tot = sum(sizes)
    S = np.empty((tot, N, N, N), dtype=np.float32)
    D = np.empty((tot, N, N, N), dtype=np.float32)
    o = 0
    for f, n in zip(fs, sizes):
        with np.load(f) as z:
            S[o:o + n] = z["s"].astype(np.float32).reshape(n, N, N, N)
            D[o:o + n] = z["d_obs"].astype(np.float32).reshape(n, N, N, N)
        o += n
    return S, D


def normalize_stats(D):
    return float(D.mean()), float(D.std() + 1e-8)


# ---------------- train ----------------
def train(args):
    N = args.N
    # --- streaming train data: never hold the full train set in host RAM (hundreds of GB at
    # N=128; slurm --mem is NOT enforced on this cluster so co-located jobs would OOM). One
    # pass computes standardization stats + valid count; epochs iterate shard-by-shard. ---
    tr_files = sorted(glob.glob(os.path.join(args.data, "train", "shard_*.npz")))
    def shard_arrays(f):                       # load one shard, drop non-finite samples
        with np.load(f) as z:
            s = z["s"].astype(np.float32).reshape(-1, N, N, N)
            d = z["d_obs"].astype(np.float32).reshape(-1, N, N, N)
        good = (np.isfinite(s).reshape(s.shape[0], -1).all(1) &
                np.isfinite(d).reshape(d.shape[0], -1).all(1))
        return s[good], d[good]
    dsum = dsq = 0.0; dcnt = 0; ntr = 0; nbad = 0
    for f in tr_files:
        s, d = shard_arrays(f)
        with np.load(f) as z:
            nbad += int(z["s"].shape[0]) - s.shape[0]
        dd = d.astype(np.float64)
        dsum += float(dd.sum()); dsq += float((dd ** 2).sum()); dcnt += dd.size; ntr += s.shape[0]
    dmu = dsum / dcnt
    dsd = float(np.sqrt(max(dsq / dcnt - dmu ** 2, 0.0))) + 1e-8
    if nbad:
        print(f"[clean] dropped {nbad} non-finite train sample(s)", flush=True)
    # val is small -> load fully into RAM
    Sval, Dval = load_split(args.data, "val", N)
    vg = (np.isfinite(Sval).reshape(Sval.shape[0], -1).all(1) &
          np.isfinite(Dval).reshape(Dval.shape[0], -1).all(1))
    Sval, Dval = Sval[vg], (Dval[vg] - dmu) / dsd
    print(f"[data] train {ntr} (streamed, {len(tr_files)} shards) val {Sval.shape} | "
          f"d_obs mu={dmu:.3f} sd={dsd:.3f}", flush=True)
    betas, alphas, abars = make_schedule(args.T)
    key = jax.random.PRNGKey(args.seed)
    key, mk = jax.random.split(key)
    model = UNet3D(C=args.C, key=mk)
    opt = optax.adam(args.lr)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

    # ---- multi-GPU data parallelism (SPMD): replicate params, shard batch over devices ----
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    devs = jax.devices()
    nd = len(devs)
    if nd > 1:
        mesh = Mesh(np.array(devs), axis_names=("data",))
        shard = NamedSharding(mesh, P("data"))     # split leading (batch) axis
        repl = NamedSharding(mesh, P())            # replicate params/opt_state
        _rep = lambda x: jax.device_put(x, repl) if eqx.is_array(x) else x
        model = jax.tree_util.tree_map(_rep, model)
        opt_state = jax.tree_util.tree_map(_rep, opt_state)
    else:
        shard = None
    put = (lambda x: jax.device_put(np.asarray(x), shard)) if shard is not None else (lambda x: jnp.asarray(x))
    print(f"[devices] {nd} GPU(s) data-parallel" + ("" if nd == 1 else " (SPMD batch-sharded)"),
          flush=True)

    def loss_one(model, s0, d, t_idx, eps):
        ab = abars[t_idx]
        s_t = jnp.sqrt(ab) * s0 + jnp.sqrt(1.0 - ab) * eps
        pred = model(s_t, d, t_idx.astype(jnp.float32) / args.T)
        return jnp.mean((pred - eps) ** 2)

    @eqx.filter_jit
    def step(model, opt_state, s0b, db, tb, epsb):
        def batch_loss(m):
            l = jax.vmap(lambda s, d, t, e: loss_one(m, s, d, t, e))(s0b, db, tb, epsb)
            return jnp.mean(l)
        loss, grads = eqx.filter_value_and_grad(batch_loss)(model)
        updates, opt_state = opt.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    @eqx.filter_jit
    def val_loss(model, s0b, db, tb, epsb):
        l = jax.vmap(lambda s, d, t, e: loss_one(model, s, d, t, e))(s0b, db, tb, epsb)
        return jnp.mean(l)

    bs = args.batch
    if nd > 1:                              # global batch must divide evenly across devices
        bs = max(nd, (bs // nd) * nd)
        if bs != args.batch:
            print(f"[devices] adjusted global batch {args.batch}->{bs} (multiple of {nd})", flush=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time(); best = 1e9
    for ep in range(args.epochs):
        tl = 0.0; nb = 0
        for si in rng.permutation(len(tr_files)):      # shuffle shard order each epoch
            S_sh, D_sh = shard_arrays(tr_files[si])
            D_sh = (D_sh - dmu) / dsd
            m = S_sh.shape[0]
            order = rng.permutation(m)
            for i in range(0, m - bs + 1, bs):
                idx = order[i:i + bs]
                key, k1, k2 = jax.random.split(key, 3)
                tb = put(jax.random.randint(k1, (bs,), 0, args.T))
                epsb = put(jax.random.normal(k2, (bs, N, N, N)))
                s0b = put(S_sh[idx]); db = put(D_sh[idx])
                model, opt_state, loss = step(model, opt_state, s0b, db, tb, epsb)
                tl += float(loss); nb += 1
            del S_sh, D_sh
        # validation (chunked in mini-batches; keep chunks a multiple of nd for sharding)
        key, k1, k2 = jax.random.split(key, 3)
        nv = min(256, Sval.shape[0]); nv = (nv // bs) * bs or bs
        vidx = rng.permutation(Sval.shape[0])[:nv]
        tv = np.asarray(jax.random.randint(k1, (len(vidx),), 0, args.T))
        ev = np.asarray(jax.random.normal(k2, (len(vidx), N, N, N)))
        vsum = 0.0; vn = 0
        for j in range(0, len(vidx) - bs + 1, bs):
            sub = vidx[j:j + bs]
            vl_b = float(val_loss(model, put(Sval[sub]), put(Dval[sub]),
                                  put(tv[j:j + bs]), put(ev[j:j + bs])))
            vsum += vl_b * len(sub); vn += len(sub)
        vl = vsum / vn
        print(f"[ep {ep:3d}] train {tl/nb:.4f} val {vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vl < best:
            best = vl
            with open(args.ckpt, "wb") as fh:
                pickle.dump({"dmu": dmu, "dsd": dsd, "C": args.C, "T": args.T}, fh)
                eqx.tree_serialise_leaves(fh, model)
            print(f"    [ckpt] saved (val {vl:.4f})", flush=True)
    print(f"[done] best val {best:.4f}")


# ---------------- sample ----------------
def sample(args):
    from wp2_hybrid_scalable import build_basis, load_test  # this sets x64=1 in env;
    jax.config.update("jax_enable_x64", False)               # keep inference in float32
    N, NCELL = args.N, args.N**3
    with open(args.ckpt, "rb") as fh:
        meta = pickle.load(fh)
        model = UNet3D(C=meta["C"], key=jax.random.PRNGKey(0))
        # ckpt was trained in float32; force the `like` tree to float32 before load
        model = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if eqx.is_array(x)
            and jnp.issubdtype(x.dtype, jnp.floating) else x, model)
        model = eqx.tree_deserialise_leaves(fh, model)
    dmu, dsd, T = meta["dmu"], meta["dsd"], meta["T"]
    betas, alphas, abars = make_schedule(T)
    s_all, d_all, sig_all, _, _ = load_test(args.data, NCELL)
    Enp = np.asarray(build_basis(N, args.P)).astype(np.float32)
    o0, o1 = args.obj_start, min(args.obj_start + args.nobj, s_all.shape[0])
    obj_idx = list(range(o0, o1))
    print(f"[sample] objs {obj_idx} T={T} n_samples={args.n_samples}", flush=True)

    @eqx.filter_jit
    def ddpm_step(model, S, d, t_idx, key):
        # S: (B,N,N,N); ancestral DDPM with predicted eps
        eps = jax.vmap(lambda s: model(s, d, t_idx.astype(jnp.float32) / T))(S)
        ab = abars[t_idx]; a = alphas[t_idx]; b = betas[t_idx]
        mean = (S - b / jnp.sqrt(1.0 - ab) * eps) / jnp.sqrt(a)
        z = jax.random.normal(key, S.shape)
        return mean + jnp.where(t_idx > 0, jnp.sqrt(b), 0.0) * z

    Z_mean = []
    for o in obj_idx:
        d = jnp.asarray((d_all[o].reshape(N, N, N).astype(np.float32) - dmu) / dsd)
        key = jax.random.PRNGKey(1000 + o)
        outs = []; nb = args.batch
        done = 0
        while done < args.n_samples:
            b = min(nb, args.n_samples - done)
            key, k0 = jax.random.split(key)
            S = jax.random.normal(k0, (b, N, N, N))
            for t in range(T - 1, -1, -1):
                key, kt = jax.random.split(key)
                S = ddpm_step(model, S, d, jnp.array(t), kt)
            outs.append(np.asarray(S).reshape(b, -1)); done += b
        Sall = np.concatenate(outs, 0)
        a_samp = Sall @ Enp.T
        a_true = Enp @ s_all[o].astype(np.float32)
        zc = (a_true - a_samp.mean(0)) / (a_samp.std(0) + 1e-8)
        Z_mean.append(zc)
        print(f"[obj {o}] low-k[:6]std(z)={zc[:6].std():.2f} all-std(z)={zc.std():.2f} "
              f"|z|={np.abs(zc).mean():.2f}", flush=True)
        np.savez(os.path.join(args.out, f"wp2_diff_n{N}_{args.tag}.npz"),
                 Z_mean=np.array(Z_mean), Z_map=np.array(Z_mean),
                 accs=np.zeros(len(Z_mean)), obj_idx=np.array(obj_idx[:len(Z_mean)]))
    print(f"[out] saved wp2_diff_n{N}_{args.tag}.npz | pooled low-k std(z)="
          f"{np.array(Z_mean)[:, :6].std():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "sample"], required=True)
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--data", default="data32_train")
    ap.add_argument("--ckpt", default="score_n32.eqx")
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    # sample-mode
    ap.add_argument("--P", type=int, default=12)
    ap.add_argument("--nobj", type=int, default=12)
    ap.add_argument("--obj_start", type=int, default=0)
    ap.add_argument("--n_samples", type=int, default=64)
    ap.add_argument("--tag", default="SC32")
    ap.add_argument("--out", default="data32_pot")
    args = ap.parse_args()
    print(f"[env] jax {jax.__version__} eqx {eqx.__version__} dev={jax.devices()[0]}")
    if args.mode == "train":
        train(args)
    else:
        sample(args)


if __name__ == "__main__":
    main()
