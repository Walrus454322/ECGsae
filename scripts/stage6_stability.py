"""Stage 6: SAE seed-stability metrics with mandatory nulls (section 6).

Metrics 6.1-6.4 are computed on held-out patients only. 6.5 is exploratory and
uses all 200 concept patients under patient-level CV (the SAE is unsupervised
and never saw a label, so this is not leakage -- but the count is fold-sensitive
at n=200, exactly as section 6.5 warns).

Every metric is reported against a null: permuted pairing (the floor), a PCA
bootstrap reference, a random untrained decoder, or the stage-3 probe spread.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation import ACT, concept_subset, load_manifest  # noqa: E402
from sae import TopKSAE  # noqa: E402
from splits import window_masks  # noqa: E402
from stability import (StreamingPearson, cosine_matrix, hungarian_pairs, mmcs,  # noqa: E402
                       permuted_pairs, principal_angles, random_decoder, topk_jaccard)

SAE_DIR = ROOT / "results" / "sae"
OUT = ROOT / "results"
# Section 6.3 specifies k in {20,100,500}, but after deduplicating by record the
# held-out pool is only 108 records: k=100 and k=500 select essentially every
# record, so Jaccard saturates at ~0.92 and 1.00 for the permuted null too.
# Rescaled to stay well inside the pool.
KS = [5, 10, 20, 40]
RS = [4, 8, 16, 32]


def load_sae(stage, k, seed, tag, d_in, expansion, dev):
    sd = torch.load(SAE_DIR / f"stage{stage}_k{k}_seed{seed}_{tag}.pt", map_location="cpu")
    sae = TopKSAE(d_in, d_in * expansion, k)
    sae.load_state_dict(sd)
    return sae.to(dev).eval()


def chunks(mm, rows, scale, win_per_batch=32):
    """Yield (w0, n_windows, (n_tok, D) float32 scaled) straight from the memmap."""
    for i in range(0, len(rows), win_per_batch):
        r = rows[i:i + win_per_batch]
        blk = np.ascontiguousarray(mm[r]).astype(np.float32) * scale
        yield i, len(r), blk.reshape(-1, blk.shape[-1])


def window_pools(sae, mm, rows, scale, dev, T):
    """-> (n_win, F) mean and max over token positions, for the given window rows."""
    F = sae.n_features
    mean = np.empty((len(rows), F), dtype=np.float32)
    mx = np.empty((len(rows), F), dtype=np.float32)
    for w0, nb, x in chunks(mm, rows, scale):
        with torch.no_grad():
            z, _, _ = sae.encode(torch.from_numpy(x).to(dev))
        z = z.view(nb, T, F)
        mean[w0:w0 + nb] = z.mean(1).cpu().numpy()
        mx[w0:w0 + nb] = z.amax(1).cpu().numpy()
    return mean, mx


def rank_by_probe(feat, y, groups):
    """Rank features by |w| of an L2 probe fit on window-level SAE activations."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(feat)
    w = LogisticRegression(C=0.1, max_iter=3000).fit(Xs, y).coef_[0]
    return np.argsort(-np.abs(w)), w


def minimal_feature_set(feat, sub, target_auc, repeats=3):
    """6.5 Smallest L1-selected feature set reaching target AUROC (exploratory)."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, str(ROOT / "scripts"))
    from stage3_probes import repeated_cv

    Xs = StandardScaler().fit_transform(feat)
    y = sub.y.values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
            m = LogisticRegression(C=C, penalty="l1", solver="liblinear",
                                   max_iter=3000).fit(Xs, y)
            sel = np.flatnonzero(m.coef_[0])
            if len(sel) == 0:
                continue
            auc, _, _ = repeated_cv(feat[:, sel], sub, repeats)
            if np.nanmean(auc) >= target_auc:
                return dict(C=C, n_features=int(len(sel)), auroc=float(np.nanmean(auc)),
                            features=sel.tolist())
    return dict(C=None, n_features=None, auroc=None, features=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--expansion", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--dense-auroc", type=float, default=0.9248, help="stage-3 stage-6 probe")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    dev = torch.device(args.device)
    rng = np.random.default_rng(0)

    man = load_manifest()
    m_tr, m_ho = window_masks(man)
    ho_rows = np.flatnonzero(m_ho)
    ho = man[m_ho].reset_index(drop=True)
    mm = np.load(ACT / f"stage{args.stage}.npy", mmap_mode="r")
    n_all, T, d_in = mm.shape
    meta0 = json.loads((SAE_DIR / f"stage{args.stage}_k{args.k}_seed{args.seeds[0]}_"
                        f"{args.tag}.json").read_text())
    scale = meta0["scale"]
    print(f"stage {args.stage}: held-out {len(ho_rows)} windows x {T} tokens = "
          f"{len(ho_rows)*T} vectors, D={d_in}, EV={meta0['ev']:.4f}")

    saes = {s: load_sae(args.stage, args.k, s, args.tag, d_in, args.expansion, dev)
            for s in args.seeds}
    W = {s: saes[s].W_d.detach().cpu().numpy() for s in args.seeds}
    F = W[args.seeds[0]].shape[1]

    print("pooling features on held-out windows ...", flush=True)
    pools = {s: window_pools(saes[s], mm, ho_rows, scale, dev, T) for s in args.seeds}

    # concept subset of held-out, for the probe-based feature ranking (6.4)
    con = concept_subset(ho)
    ci = con.index.values
    print(f"held-out concept windows={len(con)} subjects={con.subject.nunique()} "
          f"(HC={(con.groupby('subject').y.first()==0).sum()}, "
          f"MI={(con.groupby('subject').y.first()==1).sum()})")
    ranks = {s: rank_by_probe(pools[s][0][ci], con.y.values, con.subject.values)[0]
             for s in args.seeds}

    results = {"stage": args.stage, "k": args.k, "n_features": F, "tag": args.tag,
               "held_out_windows": int(len(ho_rows)), "held_out_vectors": int(len(ho_rows) * T),
               "ev": meta0["ev"], "pairs": [], "nulls": {}}

    # ---------------- 6.1-6.4 pairwise -----------------------------------
    for a, b in itertools.combinations(args.seeds, 2):
        cos = cosine_matrix(W[a], W[b])
        m = mmcs(cos)
        ia, ib, cvals = hungarian_pairs(cos)

        # 6.2 token-level Pearson, streamed (a dense z would be ~600 MB)
        sp = StreamingPearson(F)
        for _, _, x in chunks(mm, ho_rows, scale):
            xt = torch.from_numpy(x).to(dev)
            with torch.no_grad():
                za, _, _ = saes[a].encode(xt)
                zb, _, _ = saes[b].encode(xt)
            sp.update(za[:, ia].cpu().numpy().astype(np.float64),
                      zb[:, ib].cpu().numpy().astype(np.float64))
        r_tok = sp.result()

        # window-level, matching the spec's literal wording
        za_w, zb_w = pools[a][0][:, ia], pools[b][0][:, ib]
        za_c, zb_c = za_w - za_w.mean(0), zb_w - zb_w.mean(0)
        den = np.sqrt((za_c ** 2).sum(0) * (zb_c ** 2).sum(0))
        r_win = np.divide((za_c * zb_c).sum(0), den, out=np.zeros(F), where=den > 1e-12)

        # 6.3 top-k Jaccard, record-deduplicated
        jac = topk_jaccard(pools[a][1], pools[b][1], ia, ib, KS, ho.record.values)

        # 6.6 permuted-pairing null for every matched metric
        pa, pb = permuted_pairs(F, rng)
        jac_null = topk_jaccard(pools[a][1], pools[b][1], pa, pb, KS, ho.record.values)
        sp_null = StreamingPearson(F)
        for _, _, x in chunks(mm, ho_rows, scale):
            xt = torch.from_numpy(x).to(dev)
            with torch.no_grad():
                za, _, _ = saes[a].encode(xt)
                zb, _, _ = saes[b].encode(xt)
            sp_null.update(za[:, pa].cpu().numpy().astype(np.float64),
                           zb[:, pb].cpu().numpy().astype(np.float64))
        r_null = sp_null.result()

        # 6.4 principal angles on top-r probe-ranked features
        ang = {str(r): principal_angles(W[a], W[b], ranks[a][:r], ranks[b][:r]) for r in RS}
        ang_null = {str(r): principal_angles(W[a], W[b], rng.choice(F, r, replace=False),
                                             rng.choice(F, r, replace=False)) for r in RS}

        rec = dict(pair=[a, b],
                   mmcs_mean=m["mean"], mmcs_median=m["median"], mmcs_frac_gt_0_9=m["frac_gt_0_9"],
                   matched_cos_mean=float(cvals.mean()),
                   r_token_mean=float(r_tok.mean()), r_token_median=float(np.median(r_tok)),
                   r_token_frac_gt_0_5=float((r_tok > 0.5).mean()),
                   r_window_mean=float(r_win.mean()),
                   jaccard={str(k): float(v.mean()) for k, v in jac.items()},
                   null_cos_mean=float(cos[pa, pb].mean()),
                   null_r_token_mean=float(r_null.mean()),
                   null_jaccard={str(k): float(v.mean()) for k, v in jac_null.items()},
                   angles=ang, angles_null=ang_null)
        results["pairs"].append(rec)
        np.savez(OUT / f"stab_stage{args.stage}_{a}v{b}_{args.tag}.npz",
                 mmcs=m["values"], matched_cos=cvals, r_token=r_tok, r_window=r_win,
                 r_null=r_null, **{f"jac{k}": v for k, v in jac.items()},
                 **{f"jacnull{k}": v for k, v in jac_null.items()})
        print(f"  {a}v{b}: MMCS={m['mean']:.3f}(null {cos[pa,pb].mean():+.3f})  "
              f"cos*={cvals.mean():.3f}  r_tok={r_tok.mean():.3f}(null {r_null.mean():+.3f})  "
              f"J@20={jac[20].mean():.3f}(null {jac_null[20].mean():.3f})  "
              f"ang@16={ang['16']['mean']:.0f}deg", flush=True)

    # ---------------- 6.6 random decoder ---------------------------------
    mr = mmcs(cosine_matrix(random_decoder(d_in, F, 101), random_decoder(d_in, F, 102)))
    results["nulls"]["random_decoder_mmcs"] = {k: mr[k] for k in
                                               ("mean", "median", "frac_gt_0_9")}
    print(f"\nrandom-decoder MMCS floor = {mr['mean']:.3f} "
          f"(F={F} at D={d_in}: MMCS has a high floor by construction)")

    # ---------------- 6.6 PCA bootstrap reference ------------------------
    from sklearn.decomposition import PCA
    sample = np.ascontiguousarray(mm[ho_rows[::3]]).astype(np.float32).reshape(-1, d_in) * scale
    sample = sample[::5]
    pcs = [PCA(n_components=max(RS), random_state=0).fit(
        sample[np.random.default_rng(bs).choice(len(sample), len(sample), replace=True)]
    ).components_.T for bs in range(2)]
    results["nulls"]["pca_reference"] = {
        str(r): principal_angles(pcs[0], pcs[1], np.arange(r), np.arange(r)) for r in RS}
    print("PCA bootstrap reference (principal angles between resamples):")
    for r in RS:
        p = results["nulls"]["pca_reference"][str(r)]
        print(f"  r={r:<3} mean={p['mean']:5.1f}deg  frac<30deg={p['frac_below_30']:.2f}")

    # ---------------- 6.5 minimal feature set (exploratory) --------------
    print(f"\n6.5 minimal SAE feature set reaching 95% of dense AUROC "
          f"({0.95*args.dense_auroc:.4f}) -- EXPLORATORY, n=200 patients")
    all_rows = np.arange(n_all)
    con_all = concept_subset(man)
    sets = {}
    for s in args.seeds:
        pm, _ = window_pools(saes[s], mm, con_all.row.values, scale, dev, T)
        r = minimal_feature_set(pm, con_all, 0.95 * args.dense_auroc)
        sets[s] = r
        print(f"  seed {s}: n_features={r['n_features']} AUROC={r['auroc']} C={r['C']}")
    # Overlap must be measured through the matching: raw feature indices are not
    # comparable across seeds, so a naive index intersection is ~0 by construction.
    results["minimal_sets"] = {str(s): {k: v for k, v in sets[s].items() if k != "features"}
                               for s in args.seeds}
    ov = []
    for a, b in itertools.combinations(args.seeds, 2):
        Sa, Sb = sets[a]["features"], sets[b]["features"]
        if not Sa or not Sb:
            continue
        cos = cosine_matrix(W[a], W[b])
        ia, ib, _ = hungarian_pairs(cos)
        mapped = {int(ia[np.flatnonzero(ib == j)[0]]) for j in Sb
                  if len(np.flatnonzero(ib == j))}
        inter = len(set(Sa) & mapped)
        union = len(set(Sa) | mapped)
        # direction-level: how close are the two selected sets as directions?
        sub = cos[np.ix_(Sa, Sb)]
        ov.append(dict(pair=[a, b], matched_jaccard=inter / max(1, union),
                       best_cos_a_to_b=float(sub.max(axis=1).mean()),
                       best_cos_b_to_a=float(sub.max(axis=0).mean())))
    results["minimal_sets"]["overlap_pairwise"] = ov
    if ov:
        print(f"  matched-Jaccard across seed pairs = "
              f"{np.mean([o['matched_jaccard'] for o in ov]):.3f}")
        print(f"  best-cosine between selected sets  = "
              f"{np.mean([o['best_cos_a_to_b'] for o in ov]):.3f} "
              f"(random-decoder floor {results['nulls']['random_decoder_mmcs']['mean']:.3f})")

    (OUT / f"stage6_stability_stage{args.stage}_{args.tag}.json").write_text(
        json.dumps(results, indent=2))
    print(f"\nwrote results/stage6_stability_stage{args.stage}_{args.tag}.json")


if __name__ == "__main__":
    main()
