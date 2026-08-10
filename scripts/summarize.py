"""Final results table: every stability metric against its null, all configs."""
import json
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
KS = [5, 10, 20, 40]
RS = [4, 8, 16, 32]

CONFIGS = [("stage3_main", 3, "main", "stage 3, init+order"),
           ("stage3_fixedorder", 3, "fixedorder", "stage 3, init only"),
           ("stage4_main", 4, "main", "stage 4, init+order"),
           ("stage3_long", 3, "long", "stage 3, 10x steps")]


def load(stage, tag):
    p = RES / f"stage6_stability_stage{stage}_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def agg(pairs, f):
    v = [f(p) for p in pairs]
    return np.mean(v), np.std(v)


def main():
    found = [(k, s, t, lab) for k, s, t, lab in CONFIGS if load(s, t)]
    if not found:
        sys.exit("no stage-6 results yet")

    rows = []
    for key, stage, tag, label in found:
        r = load(stage, tag)
        P = r["pairs"]
        d = dict(label=label, ev=r["ev"], F=r["n_features"],
                 n_vec=r["held_out_vectors"])
        d["mmcs"], d["mmcs_sd"] = agg(P, lambda p: p["mmcs_mean"])
        d["mmcs_null"], _ = agg(P, lambda p: p["null_cos_mean"])
        d["rnd_floor"] = r["nulls"]["random_decoder_mmcs"]["mean"]
        d["cos_star"], _ = agg(P, lambda p: p["matched_cos_mean"])
        d["r"], d["r_sd"] = agg(P, lambda p: p["r_token_mean"])
        d["r_null"], _ = agg(P, lambda p: p["null_r_token_mean"])
        d["r_gt5"], _ = agg(P, lambda p: p["r_token_frac_gt_0_5"])
        for k in KS:
            d[f"j{k}"], _ = agg(P, lambda p, k=k: p["jaccard"][str(k)])
            d[f"j{k}n"], _ = agg(P, lambda p, k=k: p["null_jaccard"][str(k)])
        for rr in RS:
            d[f"a{rr}"], _ = agg(P, lambda p, rr=rr: p["angles"][str(rr)]["mean"])
            d[f"a{rr}n"], _ = agg(P, lambda p, rr=rr: p["angles_null"][str(rr)]["mean"])
            d[f"a{rr}p"] = r["nulls"]["pca_reference"][str(rr)]["mean"]
        ms = r.get("minimal_sets", {})
        ov = ms.get("overlap_pairwise", [])
        d["min_n"] = [ms[str(s)]["n_features"] for s in ("0", "1", "2", "3", "4")
                      if str(s) in ms]
        d["min_jac"] = np.mean([o["matched_jaccard"] for o in ov]) if ov else np.nan
        d["min_cos"] = np.mean([o["best_cos_a_to_b"] for o in ov]) if ov else np.nan
        rows.append(d)

    w = 22
    def line(name, fmt, key, nullkey=None):
        cells = "".join(f"{fmt.format(r[key]):>{w}}" for r in rows)
        print(f"{name:<34}{cells}")
        if nullkey:
            cells = "".join(f"{('(null ' + fmt.format(r[nullkey]) + ')'):>{w}}" for r in rows)
            print(f"{'':<34}{cells}")

    print("=" * (34 + w * len(rows)))
    print(f"{'':<34}" + "".join(f"{r['label']:>{w}}" for r in rows))
    print("=" * (34 + w * len(rows)))
    line("explained variance", "{:.4f}", "ev")
    line("held-out vectors", "{:,.0f}", "n_vec")
    print()
    print("--- 6.1 decoder direction ---")
    line("MMCS", "{:.3f}", "mmcs", "mmcs_null")
    line("random-decoder floor", "{:.3f}", "rnd_floor")
    print()
    print("--- 6.2 activation agreement (the honest metric) ---")
    line("matched-pair cosine", "{:.3f}", "cos_star")
    line("matched-pair Pearson r", "{:.3f}", "r", "r_null")
    line("frac of pairs with r > 0.5", "{:.3f}", "r_gt5")
    print()
    print("--- 6.3 top-k example overlap (Jaccard) ---")
    for k in KS:
        line(f"k={k}", "{:.3f}", f"j{k}", f"j{k}n")
    print()
    print("--- 6.4 principal angles, degrees ---")
    for rr in RS:
        line(f"r={rr}  SAE", "{:.1f}", f"a{rr}", f"a{rr}n")
        line(f"r={rr}  PCA bootstrap ref", "{:.1f}", f"a{rr}p")
    print()
    # 6.6 within-model reference: how reproducible is a *linear probe direction*
    # across CV resamples of the same model? This is the fairest anchor for
    # "how stable should we expect a direction in this representation to be".
    pw = RES / "probe_w_stage6.npy"
    if pw.exists():
        w = np.load(pw)
        wn = w / np.linalg.norm(w, axis=1, keepdims=True)
        c = wn @ wn.T
        iu = np.triu_indices(len(wn), 1)
        print("--- 6.6 within-model reference: probe direction across CV folds ---")
        print(f"{'probe pairwise cosine':<34}{c[iu].mean():>{w.shape[0] and 22}.3f}"
              f"   (vs SAE matched-pair cosine {rows[0]['cos_star']:.3f}, "
              f"MMCS {rows[0]['mmcs']:.3f})")
        print()
    print("--- 6.5 minimal feature set (EXPLORATORY, n=200) ---")
    print(f"{'set sizes':<34}" + "".join(f"{str(r['min_n']):>{w}}" for r in rows))
    line("matched Jaccard across seeds", "{:.3f}", "min_jac")
    line("best cosine between sets", "{:.3f}", "min_cos")
    print("=" * (34 + w * len(rows)))


if __name__ == "__main__":
    main()
