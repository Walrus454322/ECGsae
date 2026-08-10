"""The one patient-level split the SAE work depends on.

Section 2: SAEs train on training-patient windows only; every stability metric is
computed on held-out patients. Otherwise top-k example overlap measures
memorisation rather than agreement.

Created once, cached to data/sae_split.json, and reused by every later stage so
that all seeds and both layers see an identical split.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "sae_split.json"
HELD_OUT_FRAC = 0.20
SEED = 0


def _strata(recs):
    """Stratify on concept so HC/MI are represented on both sides of the split."""
    s = recs.groupby("subject").reason.first()
    return s.map(lambda r: {"Healthy control": "HC", "Myocardial infarction": "MI",
                            "n/a": "nosummary"}.get(r, "other"))


def build_split(force=False):
    if SPLIT.exists() and not force:
        return json.loads(SPLIT.read_text())

    recs = pd.read_csv(ROOT / "data" / "records.csv")
    strata = _strata(recs)
    rng = np.random.default_rng(SEED)
    train, held = [], []
    for name, grp in strata.groupby(strata):
        subs = np.array(sorted(grp.index))
        rng.shuffle(subs)
        n_held = max(1, int(round(len(subs) * HELD_OUT_FRAC)))
        held += subs[:n_held].tolist()
        train += subs[n_held:].tolist()

    out = dict(train=sorted(train), held_out=sorted(held), seed=SEED,
               held_out_frac=HELD_OUT_FRAC,
               strata={k: int(v) for k, v in strata.value_counts().items()})
    if set(out["train"]) & set(out["held_out"]):
        raise AssertionError("train/held-out overlap")
    SPLIT.write_text(json.dumps(out, indent=2))
    return out


def window_masks(manifest):
    """-> (train_mask, held_mask) over manifest rows, by subject."""
    sp = build_split()
    tr = set(sp["train"])
    m_tr = manifest.subject.isin(tr).values
    return m_tr, ~m_tr
