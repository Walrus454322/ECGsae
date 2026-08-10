"""Diagnostic: why is stage-6 AUROC 0.89 when section 4 expects 0.97-0.99?

Preprocessing has been ruled out (diag_preprocess.py). Two remaining hypotheses:

  H1  The 0.97-0.99 figures come from random beat/window splits with patient
      leakage -- the bug section 2 forbids. Test: score the same features under
      a random window split and see whether the number appears.

  H2  Lead i is a poor lead for MI (inferior MI shows in ii/iii/aVF, anterior in
      V1-V4). Test: rerun extraction on other leads.
"""
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import wfdb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from clef_model import build_clef_medium  # noqa: E402
from diag_preprocess import extract_pooled6  # noqa: E402
from evaluation import ACT, aggregate_auroc, concept_subset, load_manifest  # noqa: E402
from preprocess import FS, ZipReader  # noqa: E402

SPEC_CFG = dict(notch=True, band=(0.67, 40), median=True, norm="window")
ZIP = Path.home() / "Downloads" / "ptb-diagnostic-ecg-database-1.0.0.zip"


def probe_window_level(X, y, splits):
    aucs = []
    for i_tr, i_te in splits:
        sc = StandardScaler().fit(X[i_tr])
        m = LogisticRegression(C=0.01, max_iter=2000).fit(sc.transform(X[i_tr]), y[i_tr])
        p = m.predict_proba(sc.transform(X[i_te]))[:, 1]
        aucs.append(roc_auc_score(y[i_te], p))
    return np.array(aucs)


def main():
    man = load_manifest()
    sub = concept_subset(man)
    X = np.load(ACT / "pooled_stage6.npy")[sub.row.values]
    y, g = sub.y.values, sub.subject.values
    out = {}

    print("=== H1: does patient leakage produce the literature number? ===")
    # (a) patient split, patient scoring -- the correct protocol
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    pat = []
    for i_tr, i_te in skf.split(X, y, groups=g):
        sc = StandardScaler().fit(X[i_tr])
        m = LogisticRegression(C=0.01, max_iter=2000).fit(sc.transform(X[i_tr]), y[i_tr])
        pat.append(aggregate_auroc(m.predict_proba(sc.transform(X[i_te]))[:, 1], sub.iloc[i_te]))
    # (b) patient split, window scoring
    win_grouped = probe_window_level(X, y, list(skf.split(X, y, groups=g)))
    # (c) RANDOM window split, window scoring -- the forbidden split
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    win_random = probe_window_level(X, y, list(kf.split(X)))

    print(f"  (a) patient split + patient scoring   AUROC={np.nanmean(pat):.4f} (sd {np.nanstd(pat):.4f})")
    print(f"  (b) patient split + window scoring    AUROC={win_grouped.mean():.4f} (sd {win_grouped.std():.4f})")
    print(f"  (c) RANDOM window split (leaky)       AUROC={win_random.mean():.4f} (sd {win_random.std():.4f})")
    print(f"  leakage inflation (c)-(a) = {win_random.mean()-np.nanmean(pat):+.4f}")
    out["leakage"] = dict(patient=float(np.nanmean(pat)), window_grouped=float(win_grouped.mean()),
                          window_random=float(win_random.mean()))

    print("\n=== H2: is lead i the handicap? ===")
    plan = man.to_dict(orient="records")
    dev = torch.device("mps")
    model = build_clef_medium().to(dev)
    from stage3_probes import repeated_cv
    lead_out = {}
    for lead in ["i", "ii", "avf", "v2", "v5"]:
        t0 = time.time()
        zr = ZipReader(lead=lead)
        import diag_preprocess as dp
        orig = dp.ZipReader
        dp.ZipReader = lambda _zr=zr: _zr          # inject the lead-specific reader
        try:
            Xl = extract_pooled6(SPEC_CFG, plan, model, dev)
        finally:
            dp.ZipReader = orig
        a, _, _ = repeated_cv(Xl[sub.row.values], sub, repeats=3)
        lead_out[lead] = dict(auroc=float(np.nanmean(a)), sd=float(np.nanstd(a)))
        print(f"  lead {lead:<4} AUROC={np.nanmean(a):.4f} (sd {np.nanstd(a):.4f})  [{time.time()-t0:.0f}s]",
              flush=True)
        np.save(ROOT / "results" / f"diag_pooled6_lead_{lead}.npy", Xl)
    out["leads"] = lead_out

    (ROOT / "results" / "diag_gate.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
