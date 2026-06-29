#!/usr/bin/env python
"""CIRCLE WP2 -- minimal CNN warm-start (posterior-mean) training, end-to-end plumbing test.

Trains the deterministic regressor  d_obs -> s  (whitened initial field) under L2, which
converges to the posterior MEAN -- the cheap warm-start of the hybrid (main.tex sec:wp2data).
Reads the sharded .npz produced by wp2_gen_data.py.

Implemented in JAX (GPU; same stack as pmwd) because the circle env's torch is CPU-only.
No flax/optax: periodic 3D conv via lax.conv_general_dilated + jnp.pad(mode='wrap'),
and a hand-written Adam.

Reported metrics:
  - train/val MSE per epoch (baseline MSE(predict 0) = var(s) ~ 1)
  - reserved TEST: voxel correlation r, and scale-dependent cross-correlation
    r(k) = <s_true s_pred*>/sqrt(P_true P_pred). The proposal's claim is large scales
    recovered (r(k)->1 at low k), high-k reverts to prior (r(k)->0).

Run (a10):
  srun -p a10 --gres=gpu:1 -c 8 -t 00:15:00 -J cnntrain \
       $PY -u wp2_train_cnn.py --data ./data --N 32 --epochs 80
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "0")   # float32 training
import glob, argparse, time
import numpy as np
import jax, jax.numpy as jnp
from functools import partial


def load_split(data_dir, split):
    files = sorted(glob.glob(os.path.join(data_dir, split, "shard_*.npz")))
    if not files:
        raise FileNotFoundError(f"no shards in {os.path.join(data_dir, split)}")
    S, D = [], []
    for f in files:
        z = np.load(f)
        S.append(z["s"]); D.append(z["d_obs"])
    return (np.concatenate(S).astype(np.float32),
            np.concatenate(D).astype(np.float32))


def init_params(key, depth=5, ch=48, ksize=3):
    chans = [1] + [ch] * (depth - 1) + [1]
    params = []
    for i in range(depth):
        cin, cout = chans[i], chans[i + 1]
        key, k = jax.random.split(key)
        fan_in = cin * ksize ** 3
        W = jax.random.normal(k, (cout, cin, ksize, ksize, ksize)) \
            * np.sqrt(2.0 / fan_in)
        b = jnp.zeros((cout,))
        params.append((W, b))
    return params


DN = jax.lax.conv_dimension_numbers((1, 1, 4, 4, 4), (1, 1, 3, 3, 3),
                                    ("NCDHW", "OIDHW", "NCDHW"))


def forward(params, x):
    h = x
    n = len(params)
    for i, (W, b) in enumerate(params):
        h = jnp.pad(h, ((0, 0), (0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap")
        h = jax.lax.conv_general_dilated(h, W, (1, 1, 1), "VALID",
                                         dimension_numbers=DN)
        h = h + b[None, :, None, None, None]
        if i < n - 1:
            h = jax.nn.relu(h)
    return h


def mse(params, x, y):
    return jnp.mean((forward(params, x) - y) ** 2)


def batched_mse(params, X, Y, bs):
    """Full-set MSE evaluated in host->device chunks (a single N=128 forward OOMs)."""
    tot, n = 0.0, X.shape[0]
    for i in range(0, n, bs):
        tot += float(mse(params, jnp.asarray(X[i:i + bs]), jnp.asarray(Y[i:i + bs]))) \
            * (min(i + bs, n) - i)
    return tot / n


def batched_forward(params, X, bs):
    outs = [np.asarray(forward(params, jnp.asarray(X[i:i + bs])))
            for i in range(0, X.shape[0], bs)]
    return np.concatenate(outs, 0)


@partial(jax.jit, static_argnums=())
def adam_step(params, m, v, x, y, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    loss, grads = jax.value_and_grad(mse)(params, x, y)
    new_p, new_m, new_v = [], [], []
    for (W, b), (gW, gb), (mW, mb), (vW, vb) in zip(params, grads, m, v):
        nmW = b1 * mW + (1 - b1) * gW; nvW = b2 * vW + (1 - b2) * gW ** 2
        nmb = b1 * mb + (1 - b1) * gb; nvb = b2 * vb + (1 - b2) * gb ** 2
        mhW = nmW / (1 - b1 ** t); vhW = nvW / (1 - b2 ** t)
        mhb = nmb / (1 - b1 ** t); vhb = nvb / (1 - b2 ** t)
        new_p.append((W - lr * mhW / (jnp.sqrt(vhW) + eps),
                      b - lr * mhb / (jnp.sqrt(vhb) + eps)))
        new_m.append((nmW, nmb)); new_v.append((nvW, nvb))
    return new_p, new_m, new_v, loss


def rk_curve(strue, spred, box):
    n = strue.shape[-1]; dx = box / n
    kx = 2*np.pi*np.fft.fftfreq(n, d=dx); kz = 2*np.pi*np.fft.rfftfreq(n, d=dx)
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    kk = np.sqrt(KX**2+KY**2+KZ**2)
    kf = 2*np.pi/box; kny = np.pi/dx
    bins = np.arange(0.5*kf, kny, kf); m = kk > 0
    idx = np.digitize(kk[m], bins)
    Xc = np.zeros(len(bins)); Pt = np.zeros(len(bins)); Pp = np.zeros(len(bins))
    cnt = np.zeros(len(bins))
    for a, bb in zip(strue, spred):
        ta = np.fft.rfftn(a); pb = np.fft.rfftn(bb)
        cross = np.real(ta*np.conj(pb))[m]; pt = (np.abs(ta)**2)[m]; pp = (np.abs(pb)**2)[m]
        for j in range(1, len(bins)):
            sel = idx == j
            if sel.any():
                Xc[j]+=cross[sel].sum(); Pt[j]+=pt[sel].sum()
                Pp[j]+=pp[sel].sum(); cnt[j]+=sel.sum()
    good = cnt > 0; kc = 0.5*(bins[:-1]+bins[1:])
    r = np.full(len(bins), np.nan); r[good] = Xc[good]/np.sqrt(Pt[good]*Pp[good]+1e-30)
    return kc, r[1:len(kc)+1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--spacing", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=48)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    print(f"[env] jax {jax.__version__} dev={jax.devices()[0]}")
    box = args.N * args.spacing

    s_tr, d_tr = load_split(args.data, "train")
    s_va, d_va = load_split(args.data, "val")
    s_te, d_te = load_split(args.data, "test")
    dmu, dstd = d_tr.mean(), d_tr.std()
    prep = lambda d: ((d - dmu) / dstd)[:, None]
    # keep full sets on HOST (numpy); transfer per minibatch. At N=128 the whole
    # train set is ~17 GB, which must not sit resident on the GPU alongside the
    # conv autotuner workspace.
    Xtr, Ytr = prep(d_tr).astype(np.float32), s_tr[:, None].astype(np.float32)
    Xva, Yva = prep(d_va).astype(np.float32), s_va[:, None].astype(np.float32)
    Xte = prep(d_te).astype(np.float32)
    base_va = float(np.mean(s_va ** 2))
    print(f"[data] train {Xtr.shape} val {Xva.shape} test {Xte.shape} | "
          f"d_obs mu={dmu:.3e} std={dstd:.3e} | baseline val MSE={base_va:.4f}")

    key = jax.random.PRNGKey(0)
    params = init_params(key, depth=args.depth, ch=args.ch)
    m = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in params]
    v = [(jnp.zeros_like(W), jnp.zeros_like(b)) for W, b in params]
    npar = sum(int(W.size + b.size) for W, b in params)
    print(f"[model] periodic 3D CNN (JAX), depth={args.depth} ch={args.ch}, "
          f"{npar/1e3:.1f}k params")

    ntr = Xtr.shape[0]; t = 0; best = 1e9; t0 = time.time()
    rng = np.random.default_rng(0)
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(ntr); tl = 0.0
        for i in range(0, ntr, args.batch):
            idx = perm[i:i + args.batch]
            t += 1
            params, m, v, loss = adam_step(params, m, v,
                                           jnp.asarray(Xtr[idx]), jnp.asarray(Ytr[idx]),
                                           t, args.lr)
            tl += float(loss) * len(idx)
        tl /= ntr
        vl = batched_mse(params, Xva, Yva, args.batch)
        best = min(best, vl)
        print(f"[ep {ep:3d}] train_mse={tl:.4f} val_mse={vl:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        # periodic warm-start checkpoint: wall-clock death still leaves a usable pred
        if ep % 3 == 0 or ep == args.epochs:
            pred_ck = batched_forward(params, Xte, args.batch)[:, 0]
            np.savez(os.path.join(args.out, "wp2_cnn_pred.npz"),
                     true=s_te, pred=pred_ck, ep=ep, val_mse=vl)
            print(f"[ckpt ep {ep}] saved wp2_cnn_pred.npz "
                  f"(varexp={1-vl/base_va:.3f})", flush=True)
    print(f"[done] best val_mse={best:.4f} -> variance explained "
          f"{1-best/base_va:.3f}")

    pred = batched_forward(params, Xte, args.batch)[:, 0]
    true = s_te
    r_vox = float(np.corrcoef(true.ravel(), pred.ravel())[0, 1])
    kc, rk = rk_curve(true, pred, box)
    print("\n================ reserved TEST ================")
    print(f"voxel correlation r = {r_vox:.3f}  (n_test={len(true)})")
    print(f"{'k[1/Mpc]':>10} {'k[h/Mpc]':>9} {'r(k)':>7}")
    for i in range(len(kc)):
        if np.isfinite(rk[i]):
            print(f"{kc[i]:10.4f} {kc[i]*0.7:9.4f} {rk[i]:7.3f}")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].imshow(true[0].mean(0), cmap="RdBu_r"); ax[0].set_title("true s (z-mean)")
    ax[1].axhline(0, ls=":", c="k"); ax[1].axhline(1, ls=":", c="k")
    ax[1].semilogx(kc*0.7, rk, "o-", ms=4)
    ax[1].set_xlabel("k [h/Mpc]"); ax[1].set_ylabel("cross-corr r(k)")
    ax[1].set_ylim(-0.1, 1.05)
    ax[1].set_title(f"scale-dependent recovery (voxel r={r_vox:.3f})")
    fig.tight_layout()
    out = os.path.join(args.out, "wp2_cnn_warmstart.png")
    fig.savefig(out, dpi=120); print(f"\n[fig] saved {out}")
    np.savez(os.path.join(args.out, "wp2_cnn_pred.npz"),
             true=true, pred=pred, kc=kc, rk=rk, r_vox=r_vox)
    print(f"[out] saved predictions npz")


if __name__ == "__main__":
    main()
