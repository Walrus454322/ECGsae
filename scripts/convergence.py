"""Is SAE seed-instability intrinsic, or an undertraining artifact?

Section 5's gates (EV > 0.85, dead < 5%) were both cleared at 12 epochs, but EV
had already saturated (0.9861) while feature identity had not: 10x the steps
moved MMCS from 0.267 to 0.368. Any single training budget therefore gives a
lower bound on stability, not a value. This traces the whole curve.
"""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation import ACT, load_manifest  # noqa: E402
from sae import TopKSAE  # noqa: E402
from splits import window_masks  # noqa: E402
from stability import StreamingPearson, cosine_matrix, hungarian_pairs, mmcs, random_decoder  # noqa: E402

RES = ROOT / "results"
SAE_DIR = RES / "sae"
SEEDS = [0, 1, 2]
# tag -> epochs
POINTS = [("main", 12), ("mid", 40), ("long", 120), ("vlong", 360)]


def main():
    man = load_manifest()
    _, m_ho = window_masks(man)
    ho_rows = np.flatnonzero(m_ho)
    mm = np.load(ACT / "stage3.npy", mmap_mode="r")
    d_in = mm.shape[-1]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    rows = []
    for tag, epochs in POINTS:
        paths = [SAE_DIR / f"stage3_k32_seed{s}_{tag}.pt" for s in SEEDS]
        if not all(p.exists() for p in paths):
            print(f"skip {tag} ({epochs} ep): not trained yet")
            continue
        meta = json.loads((SAE_DIR / f"stage3_k32_seed{SEEDS[0]}_{tag}.json").read_text())
        scale, steps = meta["scale"], meta["steps"]

        saes = {}
        for s in SEEDS:
            m = TopKSAE(d_in, d_in * 4, 32)
            m.load_state_dict(torch.load(SAE_DIR / f"stage3_k32_seed{s}_{tag}.pt",
                                         map_location="cpu"))
            saes[s] = m.to(dev).eval()
        W = {s: saes[s].W_d.detach().cpu().numpy() for s in SEEDS}
        F = W[SEEDS[0]].shape[1]

        mm_v, cos_v, r_v, r5_v = [], [], [], []
        for a, b in itertools.combinations(SEEDS, 2):
            cos = cosine_matrix(W[a], W[b])
            mm_v.append(mmcs(cos)["mean"])
            ia, ib, cv = hungarian_pairs(cos)
            cos_v.append(cv.mean())
            sp = StreamingPearson(F)
            for i in range(0, len(ho_rows), 32):
                blk = np.ascontiguousarray(mm[ho_rows[i:i + 32]]).astype(np.float32) * scale
                x = torch.from_numpy(blk.reshape(-1, d_in)).to(dev)
                with torch.no_grad():
                    za, _, _ = saes[a].encode(x)
                    zb, _, _ = saes[b].encode(x)
                sp.update(za[:, ia].cpu().numpy().astype(np.float64),
                          zb[:, ib].cpu().numpy().astype(np.float64))
            r = sp.result()
            r_v.append(r.mean())
            r5_v.append((r > 0.5).mean())

        rows.append(dict(tag=tag, epochs=epochs, steps=steps, ev=meta["ev"],
                         dead=meta["dead_frac"], mmcs=float(np.mean(mm_v)),
                         cos=float(np.mean(cos_v)), r=float(np.mean(r_v)),
                         r_gt5=float(np.mean(r5_v))))
        print(f"{epochs:>4} ep ({steps:>6,} steps)  EV={meta['ev']:.4f}  "
              f"MMCS={np.mean(mm_v):.3f}  cos*={np.mean(cos_v):.3f}  "
              f"r={np.mean(r_v):.3f}  frac r>.5={np.mean(r5_v):.3f}", flush=True)

    if not rows:
        return
    floor = mmcs(cosine_matrix(random_decoder(d_in, 1600, 101),
                               random_decoder(d_in, 1600, 102)))["mean"]
    (RES / "convergence.json").write_text(json.dumps(dict(rows=rows, floor=floor), indent=2))

    st = [r["steps"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.plot(st, [r["mmcs"] for r in rows], marker="o", color="#2b6cb0", label="MMCS")
    ax.plot(st, [r["cos"] for r in rows], marker="s", color="#2f855a",
            label="matched-pair cosine")
    ax.plot(st, [r["r"] for r in rows], marker="^", color="#b7791f",
            label="matched-pair activation r")
    ax.axhline(floor, color="#718096", ls=":", lw=1.4,
               label=f"random-decoder MMCS floor ({floor:.3f})")
    ax.axhline(0.849, color="#c53030", ls="--", lw=1.4,
               label="probe direction across CV folds (0.849)")
    ax.set_xscale("log")
    ax.set_xlabel("optimizer steps", fontsize=9)
    ax.set_ylabel("agreement between seeds", fontsize=9)
    ax.set_title("8. SAE seed agreement vs training budget (stage 3)", fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, 0.95)
    # Legend sits below the axes: every in-axes corner collides with either the
    # rising curves or one of the two reference lines.
    ax.legend(fontsize=7.5, frameon=False, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(RES / "figures" / "fig8_convergence.png", dpi=170)
    print("wrote results/figures/fig8_convergence.png")


if __name__ == "__main__":
    main()
