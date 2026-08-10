"""Stage 3: neuron AUROCs, linear probe, PCA, layer sweep.

GATE: MI vs HC patient-level AUROC > 0.90 at stage 6. Below that the
preprocessing assumption (section 0) is wrong and the project stops.

Every split is patient-level (StratifiedGroupKFold on subject id), and every
score is computed after aggregating window -> record -> patient.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation import ACT, aggregate_auroc, concept_subset, load_manifest, patient_labels  # noqa: E402

C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
RESULTS = ROOT / "results"


def fit_probe(Xtr, ytr, gtr, Xte, C=None, inner=3, seed=0):
    """L2 logistic probe. If C is None, sweep it inside the training fold."""
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    if C is None:
        best, best_auc = C_GRID[0], -np.inf
        skf = StratifiedGroupKFold(n_splits=inner, shuffle=True, random_state=seed)
        for c in C_GRID:
            aucs = []
            for i_tr, i_va in skf.split(Xtr_s, ytr, groups=gtr):
                m = LogisticRegression(C=c, max_iter=2000).fit(Xtr_s[i_tr], ytr[i_tr])
                p = m.predict_proba(Xtr_s[i_va])[:, 1]
                if len(np.unique(ytr[i_va])) > 1:
                    aucs.append(roc_auc_score(ytr[i_va], p))
            if aucs and np.mean(aucs) > best_auc:
                best, best_auc = c, np.mean(aucs)
        C = best
    m = LogisticRegression(C=C, max_iter=2000).fit(Xtr_s, ytr)
    return m.predict_proba(Xte_s)[:, 1], m.coef_[0].copy(), C


def repeated_cv(X, sub, repeats, folds=5, C=None, sweep=True, store_w=False):
    """Repeated StratifiedGroupKFold; returns per-fold patient-level AUROCs."""
    y, g = sub.y.values, sub.subject.values
    aucs, ws, cs = [], [], []
    for r in range(repeats):
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=r)
        for i_tr, i_te in skf.split(X, y, groups=g):
            p, w, c = fit_probe(X[i_tr], y[i_tr], g[i_tr], X[i_te],
                                C=None if sweep else C, seed=r)
            aucs.append(aggregate_auroc(p, sub.iloc[i_te]))
            cs.append(c)
            if store_w:
                ws.append(w)
    return np.array(aucs), (np.array(ws) if store_w else None), cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    man = load_manifest()
    sub = concept_subset(man)
    recs = pd.read_csv(ROOT / "data" / "records.csv")
    print(f"concept windows={len(sub)}  records={sub.record.nunique()}  "
          f"subjects={sub.subject.nunique()}  (HC={ (sub.groupby('subject').y.first()==0).sum() }, "
          f"MI={ (sub.groupby('subject').y.first()==1).sum() })")

    out = {}
    t0 = time.time()

    # ---- 1. per-neuron AUROC at stage 6 ---------------------------------
    X6 = np.load(ACT / "pooled_stage6.npy")[sub.row.values]
    ypat = patient_labels(sub)
    pat_mean = pd.DataFrame(X6).groupby(sub.subject.values).mean().loc[ypat.index]
    neuron_auc = np.array([roc_auc_score(ypat.values, pat_mean.values[:, j])
                           for j in range(X6.shape[1])])
    neuron_auc = np.maximum(neuron_auc, 1 - neuron_auc)  # direction-agnostic
    top = np.sort(neuron_auc)[::-1][:10]
    print(f"\n--- 1. per-neuron AUROC (stage 6, n={X6.shape[1]} units) ---")
    print(f"max={neuron_auc.max():.4f}  top-10: {np.round(top,4).tolist()}")
    print(f"median unit={np.median(neuron_auc):.4f}  frac>0.80={np.mean(neuron_auc>0.8):.3f}")
    out["neuron_auroc"] = dict(max=float(neuron_auc.max()), top10=top.tolist(),
                               median=float(np.median(neuron_auc)))
    np.save(RESULTS / "neuron_auroc_stage6.npy", neuron_auc)

    # ---- 2. linear probe, per-fold w ------------------------------------
    print(f"\n--- 2. linear probe (stage 6, {args.repeats}x5 CV) ---")
    aucs, ws, cs = repeated_cv(X6, sub, args.repeats, store_w=True)
    print(f"patient-level AUROC mean={np.nanmean(aucs):.4f} sd={np.nanstd(aucs):.4f} "
          f"median={np.nanmedian(aucs):.4f} min={np.nanmin(aucs):.4f} max={np.nanmax(aucs):.4f}")
    print(f"selected C: {pd.Series(cs).value_counts().to_dict()}")
    wn = ws / np.linalg.norm(ws, axis=1, keepdims=True)
    cos = wn @ wn.T
    iu = np.triu_indices(len(wn), 1)
    print(f"probe-direction spread: pairwise cos mean={cos[iu].mean():.4f} "
          f"sd={cos[iu].std():.4f} min={cos[iu].min():.4f}")
    out["probe_stage6"] = dict(auroc_mean=float(np.nanmean(aucs)), auroc_sd=float(np.nanstd(aucs)),
                               w_cos_mean=float(cos[iu].mean()), w_cos_sd=float(cos[iu].std()))
    np.save(RESULTS / "probe_w_stage6.npy", ws)
    np.save(RESULTS / "probe_auroc_stage6.npy", aucs)

    gate = np.nanmean(aucs)
    print(f"\nGATE (stage 6 AUROC > 0.90): {gate:.4f} -> {'PASS' if gate > 0.90 else 'FAIL'}")

    # ---- 3. PCA ----------------------------------------------------------
    print(f"\n--- 3. PCA (stage 6) ---")
    pca_rows = []
    for r in [1, 2, 4, 8, 16, 32]:
        Xr = PCA(n_components=r, random_state=0).fit_transform(StandardScaler().fit_transform(X6))
        a, _, _ = repeated_cv(Xr, sub, max(2, args.repeats // 3), sweep=True)
        pca_rows.append((r, float(np.nanmean(a)), float(np.nanstd(a))))
        print(f"  top-{r:<2} PCs: AUROC={np.nanmean(a):.4f} (sd {np.nanstd(a):.4f})")
    ev = PCA(n_components=64, random_state=0).fit(StandardScaler().fit_transform(X6))
    cum = np.cumsum(ev.explained_variance_ratio_)
    print(f"  variance explained: r=1 {cum[0]:.3f}  r=8 {cum[7]:.3f}  r=32 {cum[31]:.3f}")
    out["pca"] = dict(rows=pca_rows, cumvar=[float(cum[i]) for i in [0, 1, 3, 7, 15, 31]])

    # ---- 4. layer sweep --------------------------------------------------
    print(f"\n--- 4. layer sweep ---")
    sweep = []
    for s in range(7):
        Xs = np.load(ACT / f"pooled_stage{s}.npy")[sub.row.values]
        a, _, _ = repeated_cv(Xs, sub, max(2, args.repeats // 3))
        sweep.append((s, Xs.shape[1], float(np.nanmean(a)), float(np.nanstd(a))))
        print(f"  stage {s} (D={Xs.shape[1]:4d}): AUROC={np.nanmean(a):.4f} (sd {np.nanstd(a):.4f})")
        np.save(RESULTS / f"layer_auroc_stage{s}.npy", a)
    out["layer_sweep"] = sweep

    # ---- 5. age-matched subset ------------------------------------------
    print(f"\n--- 5. age-matched subset (HC mean 40.2 vs MI 59.4) ---")
    age = recs.dropna(subset=["age"]).groupby("subject").age.first()
    lab = patient_labels(sub)
    common = age.index.intersection(lab.index)
    age, lab2 = age.loc[common], lab.loc[common]
    hc, mi = age[lab2 == 0], age[lab2 == 1]
    lo, hi = max(hc.min(), mi.min()), min(hc.max(), mi.max())
    keep = set(age[(age >= lo) & (age <= hi)].index)
    # greedy 1:1 nearest-age matching inside the overlap
    pool_mi = sorted(mi[mi.index.isin(keep)].items(), key=lambda kv: kv[1])
    matched = []
    used = set()
    for s_hc, a_hc in hc[hc.index.isin(keep)].items():
        cand = [(abs(a - a_hc), s) for s, a in pool_mi if s not in used]
        if not cand:
            break
        d, s_mi = min(cand)
        if d <= 5:
            used.add(s_mi)
            matched += [s_hc, s_mi]
    sub_m = sub[sub.subject.isin(matched)]
    lm = patient_labels(sub_m)
    am = age.loc[lm.index]
    print(f"  overlap age range {lo:.0f}-{hi:.0f}; matched {len(matched)} subjects "
          f"(HC={(lm==0).sum()}, MI={(lm==1).sum()}) within 5y")
    print(f"  matched age: HC mean={am[lm==0].mean():.1f}  MI mean={am[lm==1].mean():.1f}")
    # Per layer: how much of the headline AUROC is age? The apparent superiority
    # of early layers in the unmatched sweep is itself an age artefact.
    print(f"  {'stage':<7}{'all-subject':>14}{'age-matched':>14}{'drop':>9}")
    am_rows = []
    for s in range(7):
        Xs = np.load(ACT / f"pooled_stage{s}.npy")
        a_all, _, _ = repeated_cv(Xs[sub.row.values], sub, max(2, args.repeats // 2))
        a_am, _, _ = repeated_cv(Xs[sub_m.row.values], sub_m, max(2, args.repeats // 2), folds=4)
        am_rows.append((s, float(np.nanmean(a_all)), float(np.nanmean(a_am)),
                        float(np.nanstd(a_am))))
        print(f"  {s:<7}{np.nanmean(a_all):>14.4f}{np.nanmean(a_am):>14.4f}"
              f"{np.nanmean(a_all)-np.nanmean(a_am):>9.4f}")
        if s == 6:
            np.save(RESULTS / "age_matched_auroc.npy", a_am)
    out["age_matched"] = dict(n_subjects=len(matched), hc=int((lm == 0).sum()), mi=int((lm == 1).sum()),
                              hc_age=float(am[lm == 0].mean()), mi_age=float(am[lm == 1].mean()),
                              per_layer=am_rows)

    (RESULTS / "stage3_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\ndone in {time.time()-t0:.0f}s -> results/stage3_summary.json")


if __name__ == "__main__":
    main()
