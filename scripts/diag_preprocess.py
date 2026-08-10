"""Diagnostic: which preprocessing choice is costing us the stage-3 gate?

Section 0's chain is an ASSUMPTION (CLEF's dataloader is unreachable - gated HF
repo, no hyper_parameters in the checkpoint). The stage-3 gate failed at 0.8885
against an expected 0.97-0.99, so we sweep the chain's degrees of freedom and
measure stage-6 patient-level probe AUROC for each.

Cheap: pooled stage-6 only, ~35s extract + ~15s probe per variant.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from clef_model import build_clef_medium  # noqa: E402
from evaluation import concept_subset, load_manifest  # noqa: E402
from preprocess import FS, MAX_WIN, TARGET_LEN, WIN_S, ZipReader  # noqa: E402
from stage3_probes import repeated_cv  # noqa: E402

VARIANTS = {
    "A_spec":            dict(notch=True,  band=(0.67, 40),  median=True,  norm="window"),
    "B_no_median":       dict(notch=True,  band=(0.67, 40),  median=False, norm="window"),
    "C_hp005":           dict(notch=True,  band=(0.05, 40),  median=False, norm="window"),
    "D_hp005_lp100":     dict(notch=True,  band=(0.05, 100), median=False, norm="window"),
    "E_hp005_raw_mv":    dict(notch=True,  band=(0.05, 100), median=False, norm=None),
    "F_hp005_recnorm":   dict(notch=True,  band=(0.05, 100), median=False, norm="record"),
    "G_notch_only":      dict(notch=True,  band=None,        median=False, norm="window"),
    "H_hp05_lp150":      dict(notch=True,  band=(0.5, 150),  median=False, norm="window"),
}


def make_windows(sig, cfg, fs=FS):
    x = sig.astype(np.float64)
    if cfg["notch"]:
        bn, an = iirnotch(50.0, 30.0, fs)
        x = filtfilt(bn, an, x)
    if cfg["band"]:
        lo, hi = cfg["band"]
        bb, ab = butter(4, [lo / (fs / 2), min(hi, fs / 2 - 1) / (fs / 2)], btype="bandpass")
        x = filtfilt(bb, ab, x)
    if cfg["median"]:
        k1, k2 = (int(200 * fs / 1000) | 1), (int(600 * fs / 1000) | 1)
        x = x - median_filter(median_filter(x, size=k1, mode="nearest"), size=k2, mode="nearest")
    if cfg["norm"] == "record":
        sd = x.std()
        x = (x - x.mean()) / (sd if sd > 1e-8 else 1.0)

    n = fs * WIN_S
    n_win = min(MAX_WIN, len(x) // n)
    out = np.empty((n_win, TARGET_LEN), dtype=np.float32)
    for i in range(n_win):
        w = resample_poly(x[i * n:(i + 1) * n], TARGET_LEN, n)
        if cfg["norm"] == "window":
            sd = w.std()
            w = (w - w.mean()) / (sd if sd > 1e-8 else 1.0)
        out[i] = w
    return out


def extract_pooled6(cfg, plan, model, dev, batch=16):
    store = np.zeros((len(plan), 1024), dtype=np.float32)
    cap = {}
    h = model.stage_list[6].register_forward_hook(lambda m, i, o: cap.__setitem__(0, o))
    zr = ZipReader()
    buf, rows, cur, cache = [], [], None, None

    def flush():
        nonlocal buf, rows
        if not buf:
            return
        x = torch.from_numpy(np.stack(buf)).unsqueeze(1).to(dev)
        with torch.no_grad():
            model(x)
        store[np.array(rows)] = cap[0].mean(-1).float().cpu().numpy()
        buf, rows = [], []

    for i, p in enumerate(plan):
        if p["record"] != cur:
            cache = make_windows(zr.read_lead(p["dat"]), cfg)
            cur = p["record"]
        buf.append(cache[p["window"]])
        rows.append(i)
        if len(buf) >= batch:
            flush()
    flush()
    h.remove()
    return store


def main():
    man = load_manifest()
    plan = man.to_dict(orient="records")
    sub = concept_subset(man)
    dev = torch.device("mps")
    model = build_clef_medium().to(dev)

    out = {}
    for name, cfg in VARIANTS.items():
        t0 = time.time()
        X = extract_pooled6(cfg, plan, model, dev)
        Xc = X[sub.row.values]
        aucs, _, _ = repeated_cv(Xc, sub, repeats=3)
        m, s = float(np.nanmean(aucs)), float(np.nanstd(aucs))
        out[name] = dict(cfg={k: str(v) for k, v in cfg.items()}, auroc=m, sd=s)
        print(f"{name:<18} AUROC={m:.4f} (sd {s:.4f})   {cfg}   [{time.time()-t0:.0f}s]", flush=True)
        np.save(ROOT / "results" / f"diag_pooled6_{name}.npy", X)

    (ROOT / "results" / "diag_preprocess.json").write_text(json.dumps(out, indent=2))
    best = max(out, key=lambda k: out[k]["auroc"])
    print(f"\nbest: {best} at {out[best]['auroc']:.4f}")


if __name__ == "__main__":
    main()
