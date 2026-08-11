# CLEF Interpretability — within-model SAE reproducibility

Are SAE features a reproducible description of CLEF's representation, or an
artifact of the seed?

Model: CLEF-Medium (Net1D backbone, 30,654,000 trainable params).
Data: PTB Diagnostic ECG Database 1.0.0, 549 records / 290 subjects.
Concepts: healthy control (52 subjects) vs myocardial infarction (148).

## Running it

```bash
.venv/bin/python scripts/stage1_labels.py                       # label manifest
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage2_extract.py --pooled
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage2_extract.py --stage 3
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage2_extract.py --stage 4
.venv/bin/python scripts/stage3_probes.py --repeats 10          # AUROC gate
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage4_sae.py --stage 3 --seeds 0 1 2 3 4
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/stage6_stability.py --stage 3
.venv/bin/python scripts/stage7_figures.py
```

Inputs are read from `~/Downloads/` and never copied: the ptbdb zip is streamed
record-by-record (the disk had 5.6 GB free against the spec's requested 15 GB,
so the archive is never extracted).

## Gates

| Stage | Gate | Result |
|---|---|---|
| 0 | weights actually loaded | PASS — `strict=True`, 0 missing/unexpected, 30,654,000 params |
| 1 | label counts match §1 | PASS — 148 MI / 52 HC / 22 no-summary, exactly |
| 2 | CPU re-extraction bitwise identical | PASS |
| 3 | stage-6 AUROC > 0.90 | PASS at 0.9248 **after switching to lead v5** (see below) |
| 4 | dead < 5%, EV > 0.85 | PASS — k=32: EV 0.9861, dead 0.12% |

## Deviations from the spec, and why

**1. Lead v5 instead of lead `i` (§0).** On lead `i` the stage-3 gate failed at
0.8885. Two diagnostics established why, rather than assuming:

- `scripts/diag_preprocess.py` swept the §0 filter chain over 8 variants. §0's
  chain is the best of them. A 0.05 Hz highpass — the *diagnostic* ECG standard,
  which I expected to improve ST-segment fidelity — collapses to chance (0.4917),
  because baseline wander then survives and per-window z-scoring divides by a
  drift-dominated standard deviation. **Preprocessing is not the cause.**
- `scripts/diag_gate.py` decomposed the remaining gap. Random window splits
  (patient leakage, the bug §2 forbids) inflate AUROC by +0.042 *and* collapse
  fold sd from 0.052 to 0.004 — the variance collapse is the real fingerprint.
  Lead v5 beats lead `i` by +0.033. Together, v5 + leaky split reaches 0.9598,
  reconstructing §4's stated 0.97–0.99 expectation.

Changed by explicit decision after presenting both options.

**2. §0's preprocessing chain is unverified.** §0 says to confirm CLEF's own
dataloader first. That is impossible here: the HF repo is gated (401) and the
checkpoint carries no `hyper_parameters`. The chain is used as an assumption,
and the variant sweep above is the substitute evidence.

**3. §6.2 correlation is computed at token level.** §6.2 says "over held-out
windows" (n=618), but §2 claims the label-free metrics are well-powered at ~10⁶
activation vectors. Token level (97k held-out vectors) is what delivers that
power; the window-level number is reported alongside.

**4. The 22 no-summary subjects are included in unsupervised SAE training.** §1
says exclude them; §3 says include all subjects for SAE training. They are used
for SAE tokens only and never mapped to a class or used in any labelled
analysis.

**5. Extraction runs on MPS, not CPU.** CPU is 145× slower (39 min vs 16 s per
pass). The §7 determinism gate is run as a separate CPU check on a subset. MPS
is bitwise reproducible at fixed batch shape; MPS vs CPU differ by 2.6e-7
relative, below the fp16 store precision.

## Findings so far

**The headline AUROC is substantially age, not cardiology.** HC subjects average
40.2 years against MI's 59.4. Age-matching (54 subjects, HC 53.8y vs MI 54.1y)
removes ~0.11 AUROC *at every layer*. As §4 predicted, this number validates the
pipeline and is not a finding.

**Depth does not help, and its apparent harm was an age artifact.** Unmatched,
CLEF's first conv stage (0.9561) beats its last (0.9242). Age-matched, the sweep
flattens to 0.80–0.83 and the inversion disappears — stage 0 was simply the layer
most contaminated by age. Caveat: n=54 matched, fold sd ≈ 0.11.

**MI signal is not in the dominant variance directions.** PCA top-1 scores 0.44,
*below chance*; 32 PCs are needed to reach 0.87.

### The main result: EV and dead-fraction cannot certify convergence

**Read this before the Stage 6 table below, which is undertrained.**

Seed agreement is a steep function of training budget, and reconstruction
quality hides it completely:

| budget | steps | EV | MMCS | matched cos | activation r | frac r > 0.5 |
|---|---|---|---|---|---|---|
| 12 epochs | 1,164 | 0.9861 | 0.267 | 0.226 | 0.097 | 0.102 |
| 40 epochs | 3,880 | 0.9944 | 0.293 | 0.253 | 0.127 | 0.139 |
| 120 epochs | 11,640 | 0.9969 | 0.365 | 0.324 | 0.237 | 0.262 |
| 360 epochs | 34,920 | 0.9981 | **0.564** | **0.530** | **0.463** | **0.498** |

Across 30× more steps EV moves **0.012** while MMCS moves **0.297** and activation
correlation moves **0.366**. Per decade of steps the two quantities move in
*opposite* directions:

| interval | ΔEV / decade | ΔMMCS / decade | Δr / decade |
|---|---|---|---|
| 12 → 40 ep | +0.0159 | +0.051 | +0.056 |
| 40 → 120 ep | +0.0052 | +0.150 | +0.232 |
| 120 → 360 ep | **+0.0025** | **+0.417** | **+0.472** |

EV's improvement rate falls 6× while MMCS's rises 8×. Reconstruction quality is
not a weak proxy for convergence here — over this range it is **anti-correlated**
with it. The moment EV looks most converged is the moment feature identity is
moving fastest, so `EV > 0.85` is not a conservative gate but a misleading one.

At 360 epochs half the dictionary has a functionally corresponding partner in
another seed (frac r > 0.5 rises 0.102 → 0.498), and the curve is still
accelerating — 34,920 steps is not converged either.

§5 gates an SAE on `EV > 0.85` and `dead < 5%`, and both pass at 12 epochs —
where MMCS is 0.267, barely above the 0.167 random-decoder floor. Taking those
gates at face value yields the conclusion "SAE features are an artifact of the
seed." That conclusion is an artifact of the training budget. **Reconstruction
error saturates long before feature identity does, so it cannot be used as a
convergence criterion in a stability study.**

### With training, the dictionary converges but the concept-conditioned parts do not

Full §6 suite at both budgets (held-out patients, stage 3):

| metric | 12 epochs | 360 epochs | reference |
|---|---|---|---|
| MMCS (6.1) | 0.267 | **0.564** | random-decoder floor 0.167 |
| activation r (6.2) | 0.098 | **0.463** | permuted null ~0.001 |
| frac r > 0.5 | 0.102 | **0.498** | — |
| top-k Jaccard @20 (6.3) | 0.308 (null 0.221) | **0.405** (null 0.143) | margin 3× larger |
| principal angle @r=16 (6.4) | 77° | 69° | **PCA bootstrap 2.4°** |
| minimal-set Jaccard (6.5) | 0.071 | 0.123 | — |

The label-free metrics improve sharply; the two label-dependent ones barely move.
The Jaccard margin over its null triples partly because the null itself *falls*
(0.221 → 0.143) as features become more selective.

So the honest summary is split: **what the dictionary represents converges with
training, but which features a probe selects for a concept stays seed-dependent.**
Principal angles remain 69° against PCA's 2.4°, and the minimal feature sets
still share almost nothing across seeds — which is where §6.5 warned that n=200
patients would be fold-sensitive.

### Stage 6 — the actual question (AT 12 EPOCHS — UNDERTRAINED, see above)

**SAE features do not reproduce across seeds; PCA on the same activations does.**
Ten seed-pairs, held-out patients, stage 3 (stage 4 replicates it):

| metric | SAE | null | reference |
|---|---|---|---|
| MMCS (6.1) | 0.267 | 0.000 permuted | **0.167 random decoder** |
| matched-pair Pearson r (6.2) | 0.098 | 0.001 permuted | only 10.2% of pairs r > 0.5 |
| principal angles (6.4) | 72–85° | 73–84° permuted | **PCA bootstrap 2–6°** |

MMCS clears the permuted null but sits barely above the *random-decoder* floor,
which is why §6.1 was right that MMCS is meaningless without §6.6. The principal
angles are statistically indistinguishable from the permuted null while PCA
subspaces on the identical activations reproduce to within a few degrees.

**The instability is initialization-driven.** §5's ablation resolves cleanly:
fixing the data order changes nothing (MMCS 0.267 vs 0.267, r 0.097 vs 0.098,
angles 76–78° in both). The seed's effect runs through init, not data order.

**§8's predicted high-cosine/low-correlation mass does not exist.**
Pearson(cosine, r) = 0.834. Above cosine 0.7, 99% of matched pairs also have
r > 0.5; above 0.9, 100% do. Direction and function agree — so MMCS is not the
*misleading* metric §6.1 feared, it is merely a high-floored one. The real
structure is bimodal: a **5.2% reproducible core** and an **84.2% unstable bulk**.

**The concept-conditioned result swings hard, as §10 predicted.** Each seed finds
a 2–4 feature set matching the dense 1024-unit stage-6 probe (~0.92 AUROC), but
the sets are unrelated across seeds — matched Jaccard 0.071, and as directions no
closer to each other than random. Exploratory at n=200; treat as a hypothesis.

### Important caveat: the numbers above are undertrained

**§5's gates do not certify convergence.** At 12 epochs (1,164 steps) EV is
0.9861 and dead fraction 0.12% — both gates comfortably passed. But EV had
already saturated while feature *identity* had not:

| budget | steps | EV | MMCS | matched cos | activation r | frac r > 0.5 |
|---|---|---|---|---|---|---|
| 12 epochs | 1,164 | 0.9861 | 0.267 | 0.226 | 0.097 | 0.102 |
| 120 epochs | 11,640 | 0.9969 | **0.365** | **0.324** | **0.237** | **0.262** |

Ten times the steps moves MMCS by +0.098, doubling the margin over the
random-decoder floor (0.167), and *more than doubles* both mean activation
correlation and the fraction of features with a functionally corresponding
partner. So **no single training budget gives "the" stability value — each is a
lower bound**, and the table in the previous section is the 12-epoch point, not
a converged result.

Note that `frac(cos > 0.9)` is unchanged (0.0019 → 0.0019) and is a misleading
indicator here: it is so strict that almost nothing meets it at any budget. The
functional measure (`frac r > 0.5`) shows the reproducible core growing from
10.2% to 26.2%.

What has *not* changed is the comparison: 0.365 MMCS and r = 0.237 are still far
from the PCA reference (2–6° subspace angles) and the probe-direction reference
(cosine 0.849) on identical activations.

`scripts/convergence.py` traces the full curve (12 / 40 / 120 / 360 epochs).

### The data budget matters, but training dominates it ~3:1

Dictionary size varied at a matched 120-epoch budget, stage 3, 3 seeds:

| expansion | features | vectors/feature | MMCS | its floor | MMCS − floor | activation r |
|---|---|---|---|---|---|---|
| 4× | 1600 | 247 | 0.365 | 0.167 | 0.198 | 0.237 |
| 2× | 800 | 494 | 0.374 | 0.158 | 0.216 | 0.287 |
| 1× | 400 | 988 | 0.390 | 0.148 | 0.242 | 0.352 |

Quadrupling vectors-per-feature raises activation correlation by **+0.115**.
Training 30× longer at the *original* 247 vectors/feature raises it by **+0.366**.
Data budget is a real but secondary contributor; it neither explains the effect
away nor rescues the original "seed artifact" conclusion.

The MMCS floor falls with dictionary size (0.167 → 0.158 → 0.148) because MMCS
maximises over fewer candidates, so **raw MMCS is not comparable across
expansions** — each is compared against its own recomputed floor.

Caveats: 1× expansion is not an overcomplete dictionary (400 features at D=400
is a square transform), so it is a different object rather than a smaller SAE.
And §6.5's minimal-set overlap went 0.071 → 0.000 → 0.278 across the three —
non-monotonic and simply noisy at n=200, as §6.5 predicted.

## Layout

```
src/clef_model.py    strict CLEF-Medium loader + stage hooks
src/preprocess.py    zip-streamed lead extraction and filtering
src/splits.py        the one patient-level split everything reuses
src/sae.py           TopK SAE, AuxK loss, geometric-median init
src/stability.py     §6 metrics (MMCS, Hungarian, streaming Pearson, angles)
src/evaluation.py    window -> record -> patient aggregation
scripts/stage*.py    one script per stage; diag_*.py are the gate diagnostics
vendor/net1d.py      Net1D (Shenda Hong, 2020), vendored
```
