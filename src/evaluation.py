"""Patient-level evaluation helpers.

Section 2: probes train on window-level activations but MUST be scored after
aggregation to record, then patient. Scoring at window level would report an
effective n of ~2800 when the real n is 200.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACT = ROOT / "data" / "activations"


def load_manifest():
    df = pd.DataFrame(json.loads((ACT / "manifest.json").read_text()))
    df["row"] = np.arange(len(df))
    return df


def concept_subset(df):
    """Rows belonging to the two concepts under study, with a binary label (MI=1)."""
    sub = df[df.concept.isin(["HC", "MI"])].copy()
    sub["y"] = (sub.concept == "MI").astype(int)
    return sub


def patient_scores(prob, record, subject):
    """Window probabilities -> per-patient score, via record then patient."""
    d = pd.DataFrame({"p": prob, "rec": record, "subj": subject})
    per_rec = d.groupby(["subj", "rec"], observed=True)["p"].mean().reset_index()
    return per_rec.groupby("subj", observed=True)["p"].mean()


def patient_labels(sub):
    return sub.groupby("subject")["y"].first()


def aggregate_auroc(prob, sub_test):
    """AUROC at patient level for one fold's test windows."""
    from sklearn.metrics import roc_auc_score
    s = patient_scores(prob, sub_test.record.values, sub_test.subject.values)
    y = patient_labels(sub_test).loc[s.index]
    if y.nunique() < 2:
        return np.nan
    return roc_auc_score(y.values, s.values)
