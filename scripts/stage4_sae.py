"""Stage 4/5: train TopK SAEs on cached CLEF activations.

Trains on TRAINING-PATIENT windows only (section 2). Gate: dead fraction < 5%
and explained variance > 0.85.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation import ACT, load_manifest  # noqa: E402
from sae import ActivationScaler, TopKSAE, auxk_loss, explained_variance, geometric_median  # noqa: E402
from splits import window_masks  # noqa: E402

OUT = ROOT / "results" / "sae"


def set_seeds(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.mps.manual_seed(s) if torch.backends.mps.is_available() else None


def load_vectors(stage, mask):
    """(N_win, T, D) fp16 memmap -> (n_vectors, D) fp16 for the masked windows."""
    mm = np.load(ACT / f"stage{stage}.npy", mmap_mode="r")
    rows = np.flatnonzero(mask)
    X = np.ascontiguousarray(mm[rows])           # (n, T, D) fp16
    return X.reshape(-1, X.shape[-1])


def train_one(X, d_in, k, expansion, seed, epochs, batch, lr, dev,
              fixed_order=False, log_every=200, verbose=True):
    n_feat = d_in * expansion
    set_seeds(seed)

    scaler = ActivationScaler(X[np.random.default_rng(0).choice(len(X), 20000, replace=False)]
                              .astype(np.float32))
    Xt = torch.from_numpy(X)                      # fp16 on CPU, cast per batch

    sample = torch.from_numpy(
        X[np.random.default_rng(0).choice(len(X), 20000, replace=False)].astype(np.float32))
    b_pre = geometric_median(sample * scaler.scale)

    sae = TopKSAE(d_in, n_feat, k, b_pre_init=b_pre, seed=seed).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(X) / batch)
    total = steps_per_epoch * epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm))

    # dead = has not fired in one full pass (section 5)
    since_fired = torch.zeros(n_feat, device=dev)
    fire_counts = torch.zeros(n_feat, device=dev)
    # Data order is part of what a seed varies; the init-only ablation fixes it.
    order_rng = np.random.default_rng(0 if fixed_order else seed)
    log, step = [], 0
    t0 = time.time()

    for ep in range(epochs):
        perm = order_rng.permutation(len(X))
        for i in range(steps_per_epoch):
            idx = perm[i * batch:(i + 1) * batch]
            if len(idx) == 0:
                continue
            x = Xt[idx].to(dev, torch.float32) * scaler.scale
            x_hat, z, pre, _ = sae(x)

            mse = (x - x_hat).pow(2).sum(-1).mean()
            fired = (z != 0).any(0)
            since_fired += 1
            since_fired[fired] = 0
            fire_counts += (z != 0).float().sum(0)
            dead = since_fired > steps_per_epoch
            aux = auxk_loss(sae, x, x_hat, pre, dead, k_aux=2 * k)
            loss = mse + aux / 32.0                      # section 5 coeff

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            sae.normalize_decoder()

            if step % log_every == 0:
                with torch.no_grad():
                    ev = explained_variance(x, x_hat)
                log.append(dict(step=step, mse=mse.item(), ev=ev,
                                dead=float(dead.float().mean()),
                                l0=float((z != 0).float().sum(-1).mean())))
                if verbose and step % (log_every * 10) == 0:
                    print(f"    step {step:5d}/{total}  mse={mse.item():.4f} "
                          f"EV={ev:.4f} dead={dead.float().mean():.4f} "
                          f"L0={(z!=0).float().sum(-1).mean():.1f}", flush=True)
            step += 1

    # ---- final evaluation over a full pass -------------------------------
    sae.eval()
    with torch.no_grad():
        num = den = 0.0
        fired_any = torch.zeros(n_feat, dtype=torch.bool, device=dev)
        mean_x = torch.from_numpy(X[::17].astype(np.float32)).to(dev).mul_(scaler.scale).mean(0)
        for i in range(0, len(X), batch):
            x = Xt[i:i + batch].to(dev, torch.float32) * scaler.scale
            x_hat, z, _, _ = sae(x)
            num += (x - x_hat).pow(2).sum().item()
            den += (x - mean_x).pow(2).sum().item()
            fired_any |= (z != 0).any(0)
        ev_full = 1 - num / den
        dead_frac = float((~fired_any).float().mean())

    return sae, dict(seed=seed, k=k, expansion=expansion, n_features=n_feat,
                     ev=ev_full, dead_frac=dead_frac, scale=scaler.scale,
                     steps=total, secs=time.time() - t0, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--expansion", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fixed-order", action="store_true",
                    help="init-only seed variation (section 5 ablation)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    m_tr, m_ho = window_masks(man)
    print(f"stage {args.stage}: train windows={m_tr.sum()} held-out={m_ho.sum()} "
          f"(subjects {man[m_tr].subject.nunique()}/{man[m_ho].subject.nunique()})")

    X = load_vectors(args.stage, m_tr)
    d_in = X.shape[1]
    print(f"training vectors: {X.shape}  ({X.nbytes/1e6:.0f} MB fp16)  "
          f"vectors/feature = {len(X)/(d_in*args.expansion):.0f}")

    dev = torch.device(args.device)
    for seed in args.seeds:
        print(f"\n--- stage {args.stage} k={args.k} seed={seed}"
              f"{' (fixed data order)' if args.fixed_order else ''} ---")
        sae, meta = train_one(X, d_in, args.k, args.expansion, seed,
                              args.epochs, args.batch, args.lr, dev,
                              fixed_order=args.fixed_order)
        gate = meta["dead_frac"] < 0.05 and meta["ev"] > 0.85
        print(f"  FINAL EV={meta['ev']:.4f}  dead={meta['dead_frac']:.4f}  "
              f"[{meta['secs']:.0f}s]  GATE={'PASS' if gate else 'FAIL'}")
        tag = args.tag or ("fixedorder" if args.fixed_order else "main")
        name = f"stage{args.stage}_k{args.k}_seed{seed}_{tag}"
        torch.save(sae.state_dict(), OUT / f"{name}.pt")
        (OUT / f"{name}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
