# CLEF SAE Reproducibility

Do sparse autoencoder features describe what an ECG foundation model actually
represents, or do they describe where training happened to start?

Train several SAEs on the same frozen model and the same data, changing only the
random seed. If the dictionaries disagree, then "the model has a feature for X"
was never a fact about the model.

- **Model:** CLEF-Medium — Net1D backbone, 30,654,000 params, 7 residual stages, frozen.
- **Data:** PTB Diagnostic ECG Database 1.0.0 — 549 records / 290 subjects.
- **Concepts:** 2 — myocardial infarction (148 subjects) vs healthy control (52).
- **Hardware:** M1 MacBook Pro, 8 GB. 33 SAEs, ~2.5 h total training.

Everything is measured on held-out patients, every split is at the patient level,
and every metric is reported against at least one chance baseline.

## Main result: reconstruction error cannot certify SAE convergence

Explained variance is the near-universal way people decide an SAE has finished
training. It saturates long before feature identity does.

| Budget | Steps | EV | MMCS | Matched cos | Activation r | frac r > 0.5 |
|---|---|---|---|---|---|---|
| 12 epochs | 1,164 | 0.9861 | 0.267 | 0.226 | 0.097 | 0.102 |
| 40 epochs | 3,880 | 0.9944 | 0.293 | 0.253 | 0.127 | 0.139 |
| 120 epochs | 11,640 | 0.9969 | 0.365 | 0.324 | 0.237 | 0.262 |
| 360 epochs | 34,920 | 0.9981 | **0.564** | **0.530** | **0.463** | **0.498** |

Across 30× more training, EV moves **0.012** while seed agreement moves **0.297**.
Both gates a standard recipe asks for — `EV > 0.85` and `dead < 5%` — pass on the
first row, where MMCS (0.267) is barely above the random-decoder floor (0.167).

EV has no resolving power in exactly the region that decides whether features are
real. Stopping when it plateaus produces the conclusion "SAE features are an
artifact of the seed" — which is itself an artifact of the training budget. That
is the mistake this repo documents, because I made it first.

**Seed agreement was still rising at 34,920 steps, so every number here is a lower
bound, not a converged value.**

![seed agreement vs training budget](results/figures/fig8_convergence.png)

## Agreement, measured four ways against chance

"Do two dictionaries agree" isn't one question. Each measure carries its own null,
computed on 58 held-out patients the SAEs never saw.

| Measure | Undertrained | Fully trained | Chance | What it means |
|---|---|---|---|---|
| Decoder cosine (MMCS) | 0.267 | **0.564** | 0.167 | Near-random → clearly real. |
| Activation correlation | 0.098 | **0.463** | 0.001 | Matched features now fire on the same beats. |
| Share strongly agreeing | 10% | **50%** | — | Half the dictionary reproduces. |
| Top-example overlap | 0.308 | 0.405 | 0.143 | Margin over chance roughly tripled. |
| Principal angles | 77° | 69° | 78° | Barely moved — see below. |

Decoder cosine has a high floor by construction: with 1,600 candidate features a
best match scores 0.167 even between random dictionaries. 0.167, not 0, is the
real zero.

![MMCS distributions](results/figures/fig3_mmcs.png)

## The four lenses

Neurons, PCA, a linear probe and SAE features, all run on the same patients with
the same patient-level cross-validation, for MI vs healthy.

| Lens | AUROC | Size | What it tells you |
|---|---|---|---|
| Best single neuron | 0.862 | 1 of 1,024 | Only 5 of 1,024 neurons beat 0.80. The concept isn't in any one neuron. |
| Top PCA direction | 0.442 | 1 | Below chance. The largest axis of variation carries none of this concept. |
| PCA, 32 directions | 0.872 | 32 | Needs 72% of all variance and still falls short. |
| Linear probe | **0.925** | 1,024 | A direction spread across many neurons. |
| SAE features | ~0.92 | 2–4 | Matches the full probe from a handful of features. |

The concept does not live where the variance is, so unsupervised PCA looks in the
wrong place — and the SAE finds a far more compact concept-aligned basis, with 3
features beating 32 principal components. Two caveats: feature *selection* saw all
patients (only the accuracy was cross-validated), so ~0.92 is optimistic and isn't
a fair race against label-free PCA. And those 2–4 features are different features
in every seed.

## Other findings

**The instability is initialization-driven.** A seed changes both where training
starts and the order data arrives. Fixing the data order and varying only
initialization reproduces the result exactly (MMCS 0.267 vs 0.267). Shuffle order
is irrelevant.

**The subspace metric measures selection noise, not geometry.** Individual
features reach 0.564 agreement while the subspace they span stays near-orthogonal
across seeds (69°, chance 78°). The subspace was defined as the span of whichever
features a probe selects, and that selection is itself unstable — two runs can
span nearly the same space and score 69° by choosing different features to span
it with. PCA subspaces on the identical activations reproduce at **2.4°**, so
stable low-dimensional structure is plainly present. Any future version needs a
subspace defined without label-driven selection.

![principal angles, SAE vs PCA](results/figures/fig6_angles.png)

**Most of the headline accuracy is age, not cardiology.** Healthy subjects average
40.2 years against MI's 59.4; sex is balanced. Age-matching (54 subjects, 53.8y vs
54.1y) removes ~0.11 AUROC *at every layer*. The 0.925 probe AUROC validates the
pipeline; it is not a clinical finding.

**Depth buys nothing, and its apparent harm was the same age artifact.** Unmatched,
the first conv stage (0.956) beats the last (0.924). Age-matched, the sweep
flattens to 0.80–0.83 and the inversion disappears — stage 0 was simply the layer
most contaminated by age. Caveat: n=54 matched, fold sd ≈ 0.11.

![probe AUROC by depth, with age-matched line](results/figures/fig1_depth.png)

**The published 0.97–0.99 figures require patient leakage.** Splitting on windows
instead of patients inflates AUROC by +0.042 *and* collapses fold sd from 0.052 to
0.004. The variance collapse is the fingerprint: the model is recognising patients,
not disease. 0.925 is the honest number.

## Reproducing

Inputs are read from `~/Downloads/` and never copied — the ptbdb archive is
streamed record-by-record rather than extracted.

```bash
.venv/bin/python scripts/stage1_labels.py
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage2_extract.py --pooled
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage2_extract.py --stage 3
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage3_probes.py --repeats 10
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage4_sae.py --stage 3 --seeds 0 1 2 3 4
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage6_stability.py --stage 3
.venv/bin/python scripts/convergence.py
.venv/bin/python scripts/stage7_figures.py
.venv/bin/python scripts/summarize.py
```

SAE training runs at roughly **19 optimizer steps/second** on an M1 — about 31 min
per seed at 34,920 steps. Cost scales with steps, not dataset size.

Model weights, cached activations and raw per-feature arrays are gitignored;
regenerate them with `stage2_extract.py`. Tracked results are the JSON summaries
and figures.

## Layout

```
src/clef_model.py     strict CLEF-Medium loader + per-stage hooks
src/preprocess.py     zip-streamed lead extraction and filtering
src/splits.py         the one patient-level split everything reuses
src/sae.py            TopK SAE, AuxK loss, geometric-median init
src/stability.py      seed metrics (MMCS, Hungarian, streaming Pearson, angles)
src/evaluation.py     window -> record -> patient aggregation
scripts/stage*.py     one script per stage; diag_*.py are gate diagnostics
scripts/convergence.py  the training-budget sweep
vendor/net1d.py       Net1D (Shenda Hong, 2020), vendored
```

`NOTES.md` is the full working record: every gate, every deviation from the
original specification with its reasoning, and the claims that turned out wrong.

## Limits

- Nothing is converged. Seed agreement was still climbing when training stopped.
- Two concepts, not five. PTB has only 15 subjects with bundle branch block, 7 with
  hypertrophy, and no atrial fibrillation — the rest need PTB-XL.
- One model, one lead, linear readouts. Cross-model comparison is untouched.
- Age-matching leaves 54 subjects, so the flatness across depth is real but the
  ordering within it is not resolvable.
- TopK only. ReLU/L1 SAEs are known to be more seed-stable, which is not controlled
  for here.

## Data and attribution

PTB Diagnostic ECG Database 1.0.0, from PhysioNet. `data/records.csv` holds derived
de-identified metadata (database subject IDs, age, sex, diagnosis) from that public
release. Net1D is vendored from Shenda Hong's implementation.
