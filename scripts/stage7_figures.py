"""Section 8 figures. Reads only cached results; recomputes nothing."""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
SEEDS = [0, 1, 2, 3, 4]
PAIRS = list(itertools.combinations(SEEDS, 2))
KS = [5, 10, 20, 40]
RS = [4, 8, 16, 32]
C_SAE, C_NULL, C_REF = "#2b6cb0", "#c53030", "#718096"


def _style(ax, title, xl, yl):
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel(xl, fontsize=9)
    ax.set_ylabel(yl, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def fig1_depth():
    fig, ax = plt.subplots(figsize=(6, 3.4))
    rng = np.random.default_rng(0)
    for s in range(7):
        a = np.load(RES / f"layer_auroc_stage{s}.npy")
        a = a[~np.isnan(a)]
        ax.scatter(s + rng.uniform(-.16, .16, len(a)), a, s=8, alpha=.45, color=C_SAE,
                   edgecolors="none")
        ax.plot([s - .3, s + .3], [a.mean()] * 2, color="k", lw=1.6, zorder=3)
    # Age-matched means, if stage 3 recorded them: the unmatched curve's slope is
    # itself an age artefact, so showing only the unmatched line would mislead.
    try:
        am = json.loads((RES / "stage3_summary.json").read_text())["age_matched"]["per_layer"]
        ax.plot([r[0] for r in am], [r[2] for r in am], color=C_NULL, marker="s", ms=4,
                lw=1.3, label="age-matched mean (n=54)")
    except (FileNotFoundError, KeyError):
        pass
    ax.set_ylim(0.72, 1.01)
    ax.text(.99, .02, "chance = 0.50 (off-scale)", transform=ax.transAxes,
            ha="right", fontsize=7, color=C_REF)
    _style(ax, "1. Probe AUROC vs depth (repeated CV, patient-level)", "CLEF stage", "AUROC")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_depth.png", dpi=170)


def fig2_probe_spread():
    w = np.load(RES / "probe_w_stage6.npy")
    wn = w / np.linalg.norm(w, axis=1, keepdims=True)
    cos = wn @ wn.T
    iu = np.triu_indices(len(wn), 1)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(cos[iu], bins=40, color=C_SAE, alpha=.85)
    ax.axvline(cos[iu].mean(), color="k", lw=1.4,
               label=f"mean {cos[iu].mean():.3f}")
    _style(ax, "2. Probe-direction spread across CV folds (stage 6)",
           "pairwise cosine between fold weight vectors", "count")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_probe_spread.png", dpi=170)


def _pair_npz(stage, tag="main"):
    return [np.load(RES / f"stab_stage{stage}_{a}v{b}_{tag}.npz") for a, b in PAIRS]


def fig3_mmcs(stages):
    fig, axes = plt.subplots(1, len(stages), figsize=(5 * len(stages), 3.2), squeeze=False)
    for ax, st in zip(axes[0], stages):
        d = _pair_npz(st)
        mm = np.concatenate([x["mmcs"] for x in d])
        res = json.loads((RES / f"stage6_stability_stage{st}_main.json").read_text())
        null = np.mean([p["null_cos_mean"] for p in res["pairs"]])
        rnd = res["nulls"]["random_decoder_mmcs"]["mean"]
        ax.hist(mm, bins=60, color=C_SAE, alpha=.85, label=f"SAE MMCS (mean {mm.mean():.3f})")
        ax.axvline(null, color=C_NULL, ls="--", lw=1.5, label=f"permuted null ({null:.3f})")
        ax.axvline(rnd, color=C_REF, ls=":", lw=1.5, label=f"random decoder ({rnd:.3f})")
        _style(ax, f"3. MMCS, stage {st}", "max cosine to other seed", "count")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_mmcs.png", dpi=170)


def fig4_cos_vs_corr(stage=3):
    d = _pair_npz(stage)
    cos = np.concatenate([x["matched_cos"] for x in d])
    r = np.concatenate([x["r_token"] for x in d])
    from scipy.stats import pearsonr
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.scatter(cos, r, s=3, alpha=.16, color=C_SAE, edgecolors="none")
    ax.axhline(0.5, color=C_NULL, ls=":", lw=1)
    ax.axvline(0.5, color=C_NULL, ls=":", lw=1)
    core = float(((cos > 0.5) & (r > 0.5)).mean())
    bulk = float(((cos < 0.4) & (r < 0.2)).mean())
    hi_lo = float(((cos > 0.7) & (r < 0.5)).mean())
    ax.text(.03, .97,
            f"Pearson(cos, r) = {pearsonr(cos, r).statistic:.3f}\n"
            f"reproducible core (cos>.5, r>.5): {core*100:.1f}%\n"
            f"unstable bulk (cos<.4, r<.2): {bulk*100:.1f}%\n"
            f"high-cos/low-r (cos>.7, r<.5): {hi_lo*100:.2f}%",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(fc="white", ec="0.7", alpha=.92))
    ax.text(.97, .03, "§8 expected mass here — it is empty",
            transform=ax.transAxes, ha="right", fontsize=7.5, color=C_NULL)
    _style(ax, f"4. Matched-pair correlation vs cosine (stage {stage}, held-out)",
           "decoder cosine of matched pair", "activation Pearson r (token level)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cos_vs_corr.png", dpi=170)


def fig5_jaccard(stages):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for st, mk in zip(stages, ["o", "s"]):
        res = json.loads((RES / f"stage6_stability_stage{st}_main.json").read_text())
        m = [np.mean([p["jaccard"][str(k)] for p in res["pairs"]]) for k in KS]
        n = [np.mean([p["null_jaccard"][str(k)] for p in res["pairs"]]) for k in KS]
        ax.plot(KS, m, marker=mk, color=C_SAE, label=f"SAE stage {st}")
        ax.plot(KS, n, marker=mk, color=C_NULL, ls="--", label=f"permuted null stage {st}")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlim(min(KS) - 2, max(KS) + 3)
    _style(ax, "5. Top-k example overlap (record-deduplicated, 108 held-out records)",
           "k (top activating records)", "Jaccard")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_jaccard.png", dpi=170)


def fig6_angles(stage=3):
    res = json.loads((RES / f"stage6_stability_stage{stage}_main.json").read_text())
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for r, c in zip(RS, plt.cm.viridis(np.linspace(0, .85, len(RS)))):
        sae = np.mean([p["angles"][str(r)]["angles"] for p in res["pairs"]], axis=0)
        ax.plot(range(1, len(sae) + 1), sae, marker="o", ms=3, color=c, label=f"SAE r={r}")
        pca = res["nulls"]["pca_reference"][str(r)]["angles"]
        ax.plot(range(1, len(pca) + 1), pca, ls="--", color=c, alpha=.6)
    ax.axhline(90, color=C_NULL, ls=":", lw=1)
    _style(ax, f"6. Principal angles, SAE (solid) vs PCA bootstrap (dashed), stage {stage}",
           "angle index", "angle (degrees)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_angles.png", dpi=170)


def fig7_init_only(stage=3):
    """ECDF overlay: the distribution is bimodal (a large mass at r~0 plus a
    small reproducible tail), which a violin renders as an uninformative spike.
    The finding is that the two curves coincide."""
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    styles = [("main", "init + data order", C_SAE, "-"),
              ("fixedorder", "init only", C_NULL, "--")]
    stats = []
    for tag, lab, col, ls in styles:
        try:
            d = [np.load(RES / f"stab_stage{stage}_{a}v{b}_{tag}.npz") for a, b in PAIRS]
        except FileNotFoundError:
            continue
        v = np.sort(np.concatenate([x["r_token"] for x in d]))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, ls=ls, lw=1.6, label=lab)
        stats.append(f"{lab}: mean r={v.mean():.3f}, frac r>0.5={np.mean(v>0.5):.3f}")
    # permuted null for scale
    try:
        d = [np.load(RES / f"stab_stage{stage}_{a}v{b}_main.npz") for a, b in PAIRS]
        v = np.sort(np.concatenate([x["r_null"] for x in d]))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=C_REF, ls=":", lw=1.4,
                label="permuted null")
    except (FileNotFoundError, KeyError):
        pass
    ax.set_xlim(-0.15, 1.02)
    ax.text(.03, .97, "\n".join(stats), transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(fc="white", ec="0.7", alpha=.92))
    _style(ax, f"7. Seed variation: init only vs init + data order (stage {stage})",
           "matched-pair activation r", "cumulative fraction of features")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_init_only.png", dpi=170)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    stages = [s for s in (3, 4) if (RES / f"stage6_stability_stage{s}_main.json").exists()]
    made = []
    for name, fn in [("fig1", fig1_depth), ("fig2", fig2_probe_spread)]:
        fn()
        made.append(name)
    if stages:
        fig3_mmcs(stages); made.append("fig3")
        fig4_cos_vs_corr(stages[0]); made.append("fig4")
        fig5_jaccard(stages); made.append("fig5")
        fig6_angles(stages[0]); made.append("fig6")
        fig7_init_only(stages[0]); made.append("fig7")
    print("wrote:", ", ".join(made), "->", FIG)


if __name__ == "__main__":
    main()
