# Response to the reviewer

**Manuscript:** What the Benchmark Can Resolve: A Multi-Dataset Reassessment of
CNN–Transformer Hybrids for Urban Sound Event Classification (formerly "…A
Multi-Dataset, Cost-Aware Reassessment…")

**Authors:** Madhur Yadav, Kalaavathi B

We thank the reviewer for a careful and constructive report. Every comment has
been addressed. Where the reviewer asked for new experiments, they were run,
and the results are reported in the revised manuscript. Section, table and
reference numbers below refer to the revised manuscript.

> **Status of this draft.** Every response is complete. Two further runs are
> training and will be added before this letter is sent: UrbanSound8K at 60
> epochs on folds 2–10 (comment 6) and two more SONYC-UST seeds at 60 epochs. The corrected description of the US8K-Poly record must
> also be saved on Zenodo first (see "Corrections made during revision").

---

## Major comments

### 1. Inconsistent learning-rate effect (8.3 vs 7.3 points)

Both figures are correct, but they come from two different experiments, and
the original text did not say so. We checked the run logs:

- **8.3 points** is the learning-rate *selection pilot* on UrbanSound8K fold 1
  at 50 epochs: moving the hybrid from 10⁻³ to 3×10⁻⁴ raised its test
  macro-F1 by 8.3 points (`results/`, run logs).
- **7.3 and 7.1 points** are the spreads of the separate *20-epoch learning-rate
  sweep* (`results_lrsweep/`, Table 12): the ablated arm moved by 7.3 points
  and the hybrid by 7.1 across the four rates tested.

The revision names the experiment each time a figure is used. §3.4 gives the
pilot (8.3 points, 50 epochs), and §4.7 and the Discussion give the sweep
(7.1 and 7.3 points, 20 epochs, "more than five times the 1.3-point
architectural spread"). We did not adopt the tracked version's "8.3 points …
more than sixfold" in the Discussion, because that sentence describes the
sweep.

### 2. ESC-50 saturation

Agreed. The Introduction now says that saturation refers to *pretrained*
models (above 95% accuracy with AudioSet pretraining), and states that the
from-scratch models here (0.59–0.67 mean accuracy at 30 epochs and 0.72–0.74 at 60) are far from that
ceiling. §4.2 now closes on this point: the arms converge at 60 epochs although
none has approached the benchmark's ceiling.

### 3. Fold dependence and multiple comparisons

Agreed, and done from the fold-level scores rather than from the rounded
p-values. §3.4 now applies the corrected resampled *t*-test of Nadeau and
Bengio [48] to every comparison, and Holm–Bonferroni adjustment [59] within
each family. Uncorrected values are kept beside them for comparison with prior
work.

Our exact values differ slightly from the reviewer's Table A, because the
correction factor depends on the training-set size. In our protocol one further
fold is held out for validation, so an ESC-50 model trains on three folds and
n_test/n_train = 1/3, not 1/4:

| ESC-50, hybrid vs | Uncorrected p | Corrected p | Holm (corrected) |
|---|---|---|---|
| CNN baseline | 0.012 | 0.056 | 0.112 |
| Depth-matched | 0.019 | 0.079 | 0.112 |
| Attention ablated | 0.007 | 0.033 | 0.100 |

As the reviewer anticipated, no ESC-50 comparison survives Holm adjustment.
The ESC-50 claim was first softened to a consistent ordering. The longer runs
requested in comment 6 then showed that the ordering itself depends on the
training budget, and the §4.2 heading now reads "ESC-50: an ordering that
depends on the training budget". On UrbanSound8K the corrected test gives
p = 0.336–0.991 across all six pairs, so the null finding there is unchanged.
The calculation is in `scripts/fold_corrected_tests.py`.

The revised §4.2 uses three seeds per fold (comment 5) and trains each arm
at its own selected learning rate (comment 6). On that basis the same family
gives corrected p = 0.098, 0.031 and 0.080, and Holm-adjusted p = 0.160, 0.092
and 0.160. No ESC-50 comparison survives, so the conclusion above stands.
With every arm at the shared rate, the hybrid–ablated difference did survive
(Holm-adjusted p = 0.043). Comment 6 explains why that result is a tuning
artefact rather than an architectural effect.

### 4. Post-hoc power

Agreed. The observed-power analysis is replaced throughout (§3.4, §4.1, the
Table 5 caption and the Discussion) by a sensitivity analysis: the smallest
difference each design detects at 80% power, uncorrected and corrected
[60]. Because the corrected variance has a floor that no number of
repetitions removes, the analysis also gives the smallest standardised effect
that repeated cross-validation could ever resolve: d_z = 0.99 on UrbanSound8K
and 1.62 on ESC-50.

### 5. One seed per fold on UrbanSound8K and ESC-50

Done. Every arm was retrained with seeds 1 and 2 on all five ESC-50 folds and
all ten UrbanSound8K folds, giving three seeds per fold with the original seed
42. Each arm's variance is split into a between-fold and a within-fold (seed)
component, and the arms are compared on per-fold seed means with the same
corrected test (`scripts/seed_fold_analysis.py`).

**ESC-50 (complete: 60 runs, 15 per arm).** Table 6 and Figure 3 now report
three-seed results. The table below keeps every arm at the shared rate, as in
the original submission, so that the effect of the seeds can be read on its
own; comment 6 gives the comparison at each arm's own rate.

- At the shared rate the hybrid ranks first in all fifteen fold–seed runs,
  not only on every fold. With the ablated arm at its own rate it ranks first
  in fourteen of fifteen, and still on every fold.
- The fold accounts for 83–94% of each arm's variance. The within-fold seed
  standard deviation is 1.2–1.8 macro-F1 points, against a between-fold
  standard deviation of 3.1–4.9 points.
- Paired tests on per-fold seed means (k = 5, n_test/n_train = 1/3):

| ESC-50, hybrid vs | Δ, 3 seeds | Uncorrected p | Corrected p | Holm | Δ, seed 42 | Holm, seed 42 |
|---|---|---|---|---|---|---|
| CNN baseline | +4.19 | 0.025 | 0.098 | 0.098 | +4.46 | 0.112 |
| Depth-matched | +5.70 | 0.006 | 0.031 | 0.061 | +7.02 | 0.112 |
| Attention ablated | +8.85 | 0.002 | 0.014 | 0.043 | +8.77 | 0.100 |

The extra seeds sharpened two comparisons and weakened the third: the margin
over the baseline fell from 4.46 to 4.19 points while its fold-to-fold
variability grew. One methodological point: the seeds change initialisation
and data order but not the fold partition, so the three runs of a fold are
repeated measurements of one split, not additional folds. We therefore test
on per-fold seed means at k = 5 rather than treating fifteen runs as fifteen
folds, which would understate the variance. Seeds thus remove the seed
component of each fold's difference but not the limit set by five folds: the
smallest difference the design detects at 80% power is still 6.5–8.0 points
at the shared rate and 4.3–7.3 points at the selected rates
(`results_esc50_seeds/seed_fold_esc50.json`).
**UrbanSound8K (complete: 80 new runs, 30 per arm with seed 42).** Tables 4
and 5 now report the three-seed results beside the seed-42 ones, every arm at
its selected rate (the ablated arm at 10⁻³).

- No pair is significant on per-fold seed means: uncorrected p = 0.161–0.794,
  corrected p = 0.336–0.861, Holm 1.00 throughout. Each seed analysed alone gives the same
  verdict under the corrected test (smallest corrected p: seed 42 0.336,
  seed 1 0.078, seed 2 0.110),
  although the uncorrected test would have declared a different pair
  significant with seed 1 (the ablated arm over the baseline, p = 0.015) and
  with seed 2 (the hybrid over the depth-matched control, p = 0.026).
- The fold accounts for 72–83% of each arm's variance. The within-fold seed
  standard deviation, 1.8–2.8 macro-F1 points, exceeds every architectural
  difference (1.07 points at most), so a single run per fold can misorder the
  arms on any one fold; the hybrid ranks first in 11 of the 30 fold–seed runs.
- Every |d_z| is at most 0.48, below the floor of 0.99 that no number of
  repetitions can cross. The hybrid leads the baseline by 1.07 points on three
  seeds against 0.95 on seed 42.

| UrbanSound8K pair | Δ, 3 seeds | Uncorrected p | Corrected p | Holm | Δ, seed 42 | Holm, seed 42 |
|---|---|---|---|---|---|---|
| Hybrid vs attention ablated | +0.21 | 0.794 | 0.861 | 1.00 | +1.32 | 1.00 |
| Hybrid vs depth-matched | +0.70 | 0.256 | 0.439 | 1.00 | +0.93 | 1.00 |
| Hybrid vs cnn baseline | +1.07 | 0.275 | 0.459 | 1.00 | +0.95 | 1.00 |
| Depth-matched vs Attention ablated | −0.49 | 0.324 | 0.504 | 1.00 | +0.39 | 1.00 |
| CNN baseline vs Attention ablated | −0.85 | 0.161 | 0.336 | 1.00 | +0.37 | 1.00 |
| CNN baseline vs Depth-matched | −0.36 | 0.636 | 0.752 | 1.00 | −0.02 | 1.00 |

On UrbanSound8K, as on ESC-50, the extra seeds confirm the verdict without
changing what limits it: the ten-fold partition (`results_5fold_seeds/seed_fold_us8k.json`).

### 6. Undertrained runs

Done in two ways. First, every arm was retrained with a doubled budget of 60
epochs, all else unchanged: on ESC-50 (three seeds per fold), US8K-Poly
(three seeds), SONYC-UST, and UrbanSound8K fold 1. Second, the
attention-ablated arm, which selected 10⁻³ on the UrbanSound8K pilot but had
been trained at the hybrid's 3×10⁻⁴ elsewhere, was retrained at its own rate on
ESC-50, US8K-Poly and SONYC-UST. That removes the training asymmetry the
original text disclosed (`scripts/budget_analysis.py`).

**60-epoch results: the reviewer's concern changes the paper's conclusion.**
All four benchmarks are complete:

| Benchmark (metric, runs per arm) | Arm | 30 epochs | 60 epochs | Best epoch, 60-epoch runs |
|---|---|---|---|---|
| ESC-50 (macro-F1, 15) | Hybrid | 0.652 | 0.713 | 44–60 |
| | CNN baseline | 0.610 | 0.719 | 45–60 |
| | Depth-matched | 0.595 | 0.723 | 46–60 |
| | Ablated (10⁻³) | 0.625 | 0.727 | 46–60 |
| US8K-Poly (macro-AUPRC, 3) | Hybrid | 0.848 | 0.851 | 27–41 |
| | CNN baseline | 0.822 | 0.859 | 43–57 |
| | Depth-matched | 0.812 | 0.839 | 47–50 |
| | Ablated (3×10⁻⁴) | 0.727 | 0.787 | 42–58 |
| UrbanSound8K fold 1 (macro-F1, 1) | Hybrid | 0.781 | 0.778 | 17 |
| | CNN baseline | 0.725 | 0.763 | 20 |
| | Depth-matched | 0.774 | 0.770 | 39 |
| | Ablated (10⁻³) | 0.751 | 0.737 | 34 |
| SONYC-UST (micro-AUPRC, 1) | Hybrid | 0.746 | 0.779 | 39 |
| | CNN baseline | 0.738 | 0.773 | 44 |
| | Depth-matched | 0.727 | 0.739 | 50 |
| | Ablated (3×10⁻⁴) | 0.718 | 0.752 | 31 |

- **ESC-50.** The hybrid was first on every fold at 30 epochs. At 60 it is
  first on none and has the lowest mean. The architectural spread falls from
  5.7 points to 1.4. One difference survives correction, the depth-matched
  control over the hybrid (+0.92 points, Holm-adjusted p = 0.010); §4.2
  explains why we do not read it as an established advantage.
- **US8K-Poly.** The baseline overtakes the hybrid on every seed (+0.84
  macro-AUPRC, +1.53 micro-AUPRC). The decomposition becomes 5.24 points for
  depth and 1.17 for attention, from 8.53 and 3.54. The attention term is
  positive on all three seeds but not significant (p = 0.072).
- **UrbanSound8K fold 1.** The hybrid stays first, but its lead over the
  baseline falls from 5.6 to 1.4 points. This is one fold and one seed.
- **SONYC-UST.** Three arms gain 3.3–3.4 points, so our earlier statement that
  this comparison was not limited by the training budget was wrong and is
  removed. The hybrid leads the baseline by 0.67 points on micro-AUPRC and
  trails it by 0.38 on macro-AUPRC. We added a paired bootstrap over the test
  clips (`scripts/sonyc_bootstrap.py`): the 95% interval of this comparison
  contains zero on both metrics at both budgets. The depth-matched control
  stays below the baseline on every metric at both budgets. Each arm was
  trained once, and §4.5 says that the intervals omit training variation.
- **Convergence.** On ESC-50, validation macro-F1 rose 4.5–8.2 points over the
  last ten of 30 epochs and 0.5–1.1 points over the last ten of 60. Best epochs
  near the end are expected there, because the one-cycle schedule anneals the
  learning rate to the last epoch.

The hybrid's lead at 30 epochs was therefore one of convergence speed. The
abstract, contributions, §4.2, §4.4, §4.5, the Discussion, the Limitations and
the Conclusion are rewritten accordingly, Tables 6, 8, 9 and 10 and Figures 3 and 5
report both budgets, and the early-stopping rule is now stated in §3.4. The
overlap analysis now averages three seeds rather than one and groups clips by
how many events actually overlap (see "Corrections made during revision"). It
shows the hybrid's margin over the baseline narrowing with overlap where the
original text called it flat.

While doing this we corrected an error of our own: the "pooled" US8K-Poly seed
standard deviation of 0.67 was an arithmetic mean of the four arms' values. The
pooled value is 0.74, and the manuscript now gives it.

**Ablated arm at its own rate, ESC-50 (complete: 15 runs, three seeds per
fold).** The reviewer's concern was well founded. At 10⁻³ the ablated arm
reached 0.625 macro-F1, against 0.563 at the shared 3×10⁻⁴. That is 6.2
points higher, and higher on every fold, a shift larger than the whole
architectural spread at the selected rates (5.7 points).

| ESC-50, hybrid vs | Δ | Uncorrected p | Corrected p | Holm |
|---|---|---|---|---|
| CNN baseline | +4.19 | 0.025 | 0.098 | 0.160 |
| Depth-matched | +5.70 | 0.006 | 0.031 | 0.092 |
| Attention ablated, own rate (10⁻³) | +2.67 | 0.019 | 0.080 | 0.160 |
| *Attention ablated, shared rate (3×10⁻⁴)* | *+8.85* | *0.002* | *0.014* | *0.043* |

At the shared rate, the hybrid's margin over the ablated arm survived
correction. At the arm's own rate it shrinks to 2.67 points and does not.
At 60 epochs the same change of rate costs 1.2 points and changes no
conclusion. §4.2 and Table 6 now report every arm at its selected rate, with the
shared-rate row kept for comparison. The abstract and conclusion no longer
describe any ESC-50 difference as significant, and §4.7 cites this as a
direct instance of the tuning bias. At its own rate the ablated arm also
beats the depth-matched control on every fold (+3.03 points, corrected
p = 0.012; Holm over all six pairs, 0.074). On ESC-50, then, encoder depth
without attention does not help.

**Ablated arm at its own rate, US8K-Poly (complete: 3 seeds).** Here the rate
mattered little. At 10⁻³ the arm reached 0.733 ± 0.016 macro-AUPRC against
0.727 ± 0.009 at the shared rate, +0.56 points and not consistent in sign
across seeds (+1.53, −0.84, +0.98). These are 30-epoch values; the check was not repeated at 60 epochs. The
attention term (+3.54) is unaffected, and the depth term becomes +7.98 instead
of +8.53, so the ablation alone would overstate attention 3.3-fold instead of
3.4-fold. §4.4 and Table 8 report both rates.

**Ablated arm at its own rate, SONYC-UST (complete: one run, as for every arm
there).** Again a small change: 0.724 micro-AUPRC at 10⁻³ against 0.718 at the
shared rate (+0.62), macro-AUPRC 0.582 against 0.576, macro-F1 0.493 against
0.500. These are 30-epoch values. The arm stays last there, and the ordering hybrid >
CNN > depth-matched > ablated is unchanged. §4.5 and Table 10 report both rates.

**What changed across the paper.** The shared rate cost the ablated arm 6.2
points on ESC-50 and under one point on the two multi-label benchmarks. Methods
now say that the arm was retrained at its selected rate on every benchmark. §4.7
states that the bias of a single shared rate varies in size by benchmark, with
the three measured values. The limitation that the ablated arm ran only at the
shared rate is replaced by the measured result. It also says what remains
untested: rates tuned separately on each benchmark.

### 7. "Cost-aware" is not supported by latency

We took the second option. No edge device was available to us, so "Cost-Aware"
is removed from the title and the latency column from Table 3. The latency
sentences in Methods and the Limitations are replaced by a statement of why
latency is not reported: CPU timing on the development laptop varied by a
factor of six between sessions. Parameters and multiply–accumulate operations
are now the stated cost axis throughout. §3.1 and the Limitations state that the
real-time criterion of Eq. (3) is not verified on deployment hardware.

### 8. Unfair pretraining comparison

Done. Three pretrained references are now compared with the from-scratch arms on
the same five UrbanSound8K folds:

- a frozen probe of **PANNs CNN14** [6] (the 16 kHz checkpoint), a pretrained
  convolutional network;
- the frozen **AST** probe, now fed its native 16 kHz Kaldi filterbank input; and
- the same AST with native input, **fully fine-tuned**.

While preparing this, we found an error in the original manuscript. The AST
probe had been fed the shared 22.05 kHz log-mel front-end, rescaled, not the
backbone's own 16 kHz input as the text stated. The text is corrected, and the
probe is rerun with its native input so that both pretrained backbones see the
input they were trained on.

The interrupted AST fine-tune (0.868 on fold 1) was rerun to completion with
native input on all five folds and is now reported as a result. The single
interrupted figure is removed from the paper.

**CNN14 probe (complete: folds 1–5).** The frozen CNN14 reached 0.855 ± 0.040
macro-F1 (accuracy 0.844) with 0.02 M trainable parameters, using its own
16 kHz log-mel front-end and the same 20-epoch probe recipe as AST.

| CNN14 probe vs | Δ (points) | 95% CI | Uncorrected p | Corrected p (Holm) |
|---|---|---|---|---|
| Depth-matched | +7.33 | [+1.85, +12.81] | 0.021 | 0.045 (0.136) |
| CNN–Transformer | +7.49 | [+1.50, +13.48] | 0.026 | 0.055 (0.136) |
| CNN baseline | +8.76 | [+1.48, +16.04] | 0.029 | 0.061 (0.136) |
| Attention ablated | +8.91 | [+3.49, +14.32] | 0.010 | 0.024 (0.096) |
| AST probe (shared front-end) | +2.81 | [−2.95, +8.57] | 0.247 | 0.354 |

What this changes in the paper:

- **The gain belongs to pretraining, not to the transformer.** A pretrained
  CNN gains at least as much as the pretrained transformer. It does so at
  7.99 GMACs against AST's 103.35, about a thirteenth of the computation and
  1.2 times the hybrid's. The CNN14–AST difference is not resolved at five
  folds.
- **CNN14's gains are larger but less even across folds.** It trails the hybrid
  only on fold 5, and its gain ranges from +2.0 to +13.9 points. None survives
  Holm adjustment, whereas all four AST comparisons do. Its fold spread (0.040)
  is just below the from-scratch range on the same folds (0.045–0.064), but no
  paired test of equal variance separates them (see the correction below).
- **We withdrew one claim.** The original text read AST's losses on *drilling*
  and *car_horn* as evidence that pretrained and from-scratch representations
  are complementary. CNN14 does not lose on either class (+0.2, −0.2), while
  gaining even more on the stationary classes (+23.2 on *air_conditioner*;
  per-class correlation r = −0.834). Those losses therefore belong to the AST
  pipeline, not to pretraining. The claim is removed from §4.6, the Discussion
  and the Conclusion, and from the future-work list.
- **Memory is a separate constraint.** CNN14 has 80.8 M parameters, 24 times
  the hybrid's. The deployment paragraph now says that a node limited by memory
  rather than computation would still rank the models differently.

§4.6, Table 3 (new row), Table 11 (new CNN14 block), the abstract,
contribution (v), the Discussion and the Conclusion are updated. The analysis is
`scripts/cnn14_analysis.py`, and its output is `results_cnn14/cnn14_analysis.json`.

**Native-input AST probe (complete: folds 1–5).** Fed its own 16 kHz filterbank,
the frozen AST probe reached 0.853 ± 0.055 macro-F1 (accuracy 0.845), with the
same 0.01 M trainable parameters and 20-epoch recipe.

| Native AST probe vs | Δ (points) | 95% CI | Uncorrected p | Corrected p (Holm) |
|---|---|---|---|---|
| Depth-matched | +7.12 | [+4.40, +9.84] | 0.002 | 0.005 (0.010) |
| CNN–Transformer | +7.28 | [+5.86, +8.70] | <0.001 | <0.001 (0.002) |
| CNN baseline | +8.55 | [+4.49, +12.60] | 0.004 | 0.011 (0.011) |
| Attention ablated | +8.69 | [+5.89, +11.50] | 0.001 | 0.003 (0.008) |
| AST probe, shared front-end | +2.60 | [+0.46, +4.73] | 0.028 | 0.059 |
| CNN14 probe | −0.21 | [−5.49, +5.07] | 0.917 | 0.935 |

What this changes in the paper:

- **CNN14's lead came from the front-end.** On their own inputs the two
  pretrained backbones are level (0.853 against 0.855, corrected p = 0.935).
  The convolutional one gets there at a thirteenth of the computation, so the
  gain belongs to pretraining, not to the transformer.
- **The shared front-end understated the original AST probe by 2.6 points.**
  The native-input probe is ahead on all five folds (corrected p = 0.059). With
  native input every comparison with the from-scratch arms survives Holm
  adjustment, and the gains rise from 4.5–6.1 to 7.1–8.7 points. The original
  rows are kept in Table 11 as a comparison of complete pipelines and labelled
  as such.
- **The transient losses persist on native input but are smaller.** *drilling*
  moves from −4.5 to −1.2 and *car_horn* from −4.0 to −2.8 against the hybrid.
  CNN14 does not lose on either class, so the losses belong to the AST backbone,
  not to its front-end or to pretraining.
- **Fold behaviour is unchanged.** The fold spread is 0.055, again inside the
  from-scratch range, and fold difficulty correlates with the from-scratch mean
  at r = +0.946.

§4.6, Table 3 (new row), Table 11 (new native-input block), the abstract,
contribution (v), the Discussion, the Limitations and the Conclusion are
updated. The analysis is `scripts/ast_native_analysis.py`, and its output is
`results_ast_native/ast_native_analysis.json`; the paired tests are also in the
"probes" family of `scripts/fold_corrected_tests.py`.

**AST fine-tune (complete: folds 1–5).** All 86.19 M parameters were trained on
the native input for 15 epochs at 10⁻⁵ and batch size 2, the largest our GPU
holds. It reached 0.872 ± 0.047 macro-F1 (accuracy 0.862).

| Fine-tuned AST vs | Δ (points) | 95% CI | Uncorrected p | Corrected p (Holm) |
|---|---|---|---|---|
| Depth-matched | +9.08 | [+7.52, +10.65] | <0.001 | <0.001 (<0.001) |
| CNN–Transformer | +9.24 | [+5.39, +13.09] | 0.003 | 0.007 (0.007) |
| CNN baseline | +10.51 | [+6.81, +14.21] | 0.001 | 0.004 (0.007) |
| Attention ablated | +10.66 | [+9.30, +12.01] | <0.001 | <0.001 (<0.001) |
| AST probe, native input | +1.96 | [−1.10, +5.02] | 0.150 | 0.241 |
| CNN14 probe | +1.75 | [−3.13, +6.63] | 0.375 | 0.484 |

What this changes in the paper:

- **The gain from pretraining is confirmed and slightly larger.** The fine-tuned
  model beats every from-scratch arm on every fold, and all four comparisons
  survive Holm adjustment.
- **The frozen probe was a fair reference.** Training the whole backbone adds
  2.0 points, which five folds cannot resolve, and the result is level with a
  frozen CNN14.
- **The reading of the transient losses is narrowed.** We had attributed the AST
  losses on *drilling* and *car_horn* to the backbone. After fine-tuning
  *car_horn* becomes a gain (+5.1) while *drilling* stays behind (−2.2), so the
  text now says only that they are not a cost of pretraining itself.
- **Limits.** The fine-tune used one recipe that was not tuned, with one seed per
  fold. The paper calls it a reference, not a ceiling.

**A correction we made ourselves.** The manuscript said that the probes' fold
standard deviations lie inside a 0.038–0.063 range of the from-scratch arms. That
range mixed ten-fold and five-fold values. On folds 1–5 it is 0.045–0.064, and
CNN14 (0.040) lies just below it. Pitman–Morgan tests separate no pretrained
model from any from-scratch arm (p ≥ 0.119), so the text now says that
pretraining does not *measurably* reduce fold variance.

§4.6, Tables 1, 3 and 11 (new fine-tune block), contribution (v), the
Discussion, the Limitations and the Conclusion are updated. The analysis is
`scripts/ast_ft_analysis.py`, and its output is
`results_ast_ft/ast_ft_analysis.json`.

---

## Minor comments

1. **Abstract, uncorrected p-values.** Done, then superseded. After the
   60-epoch results (comment 6) the abstract no longer gives ESC-50 p-values. It
   reports the ordering at both budgets, and §4.2 gives uncorrected and
   corrected values side by side.
2. **References.** Done: 63 references, up from 33. The additions are recent
   audio models (EAT [33], M2D [34], CED [36] and Audio Mamba [37], alongside
   BEATs [32], which was already cited),
   hybrids (Conformer [38], Kong et al.'s CNN–Transformer [39]), a review of
   the DCASE challenge series [27], urban sensing and edge deployment
   [18, 44], soundscape synthesis (Scaper [56], DCASE [57]), and the
   statistics and practice of comparing learning algorithms [47], [49]–[55]. A final pass
   added seven works from 2025 and 2026: two CNN–Transformer hybrids for urban
   sound [13], [14], a comparison of official and random UrbanSound8K splits
   [16], a study of data leakage in audio classification [17], self-supervised
   pretraining on mixtures for polyphonic soundscapes [19], an evaluation suite
   for audio encoders [26] and an open audio encoder [35]. Each reference was
   checked against Crossref or the publisher, and each is cited where it bears
   on the argument.
3. **Table 1.** Done: fifteen prior studies plus this work, each checked against
   its full text (three were added in a final pass: Ijaz et al. [13], Altayeva
   and Omarov [14] and Yurtsever [16]), with columns for architecture, evaluation data,
   spread/significance and reported cost. The check corrected three rows of
   the original table. Salamon and Bello [5] *do* report per-fold spread and a
   paired *t*-test. Nogueira et al. [12] *do* report GPU memory and run time.
   Schmid et al. [10] evaluate on AudioSet and measure GPU throughput. The
   research-gap paragraph (§2.4) now follows the corrected table.
4. **US8K-Poly release.** The benchmark is deposited on Zenodo at
   https://doi.org/10.5281/zenodo.25285684: 8,697 audio
   files, the annotations (a complete mixing manifest giving class, onset,
   duration, SNR and source file for every event), the generator script, a
   README, the CC BY-NC 3.0 licence inherited from UrbanSound8K, and SHA-256
   checksums. Note that the generator is not Scaper itself. It is a standalone
   reimplementation of Scaper's soundscape-synthesis procedure [56], and
   §3.2 now says so. The DOI is given in the Data availability statement.
   One statement about the release was wrong and is corrected; see item 2 of
   "Corrections made during revision" below.
5. **Software versions.** Checked against the environment used: PyTorch
   2.14.0, CUDA 13.0, torchaudio 2.11.0, Python 3.14 (§3.4).
6. **§4.2 heading.** Replaced, as noted under comment 3.

---

## Corrections made during revision

A final check of both manuscripts against the data and the cited papers found
the errors below. None changes a main result, and each is corrected in both
versions of the manuscript.

1. **Overlap in US8K-Poly.** The manuscript called the number of events in a
   soundscape the number of *simultaneous* events. Onsets are random, so the
   events of a clip need not overlap: 101 of the 1,129 test clips with two or
   more events contain no overlap at all. §4.4, Table 9 and Figure 5 now group
   clips by maximum polyphony, the greatest number of events active at any
   instant, computed from the annotated onsets and durations; this is the
   measure used for URBAN-SED [56]. Table 9 keeps the grouping by event count.
   The conclusion is unchanged. From clips without overlap to clips where four
   events coincide, the hybrid's margin over the baseline falls from +3.3 to
   +2.0 macro-AUPRC points at 30 epochs and from +0.5 to −0.8 at 60, and at 60
   epochs the baseline leads on overlapping clips by 1.0 point (95% clip
   bootstrap [0.3, 1.8]). The attention term rises from +0.3 to +1.1 points
   with overlap, a change the bootstrap does not resolve ([−0.8, +2.4]).
   Contribution (ii), §3.2, Table 2 (a new row counts clips with overlapping
   events) and the Discussion use the corrected wording
   (`scripts/poly_overlap_budget.py --by peak`,
   `results_poly_e60/overlap_by_peak.json`).
2. **Source recordings across splits.** §3.2 said that the excerpts of one
   recording share an UrbanSound8K fold, and that no source recording is heard
   in more than one US8K-Poly split. Neither holds exactly. Five of the 1,297
   UrbanSound8K recordings occur in two folds, always under different labels
   (152 clips, 1.7%); a random 80/20 split would place 96% of test clips beside
   another excerpt of their recording in training. One of the five, recording
   180937, supplies *jackhammer* clips to the US8K-Poly training split and
   *drilling* clips to its validation split. No test recording occurs in
   training or validation, so no reported result changes. §3.2, the dataset
   README and the Zenodo description are corrected
   (`scripts/split_leakage.py`, `results_5fold/split_leakage.json`).
3. **Reference [12].** The Discussion said that the gain Nogueira et al. [12]
   report for transformers over CNNs on UrbanSound8K would fall inside our
   confidence intervals and was best explained by protocol. Their full text
   gives a gain of 6.0 macro-F1 points on the official folds, outside our
   intervals, and only their transformer was pretrained on AudioSet. The
   Discussion now attributes the difference to pretraining, in line with §4.6,
   where an AudioSet-pretrained CNN matches the pretrained transformer.
4. **Fold and architectural spread.** Two sentences described the factor of
   twelve as a ratio of fold variance or standard deviation to the
   architectural effect. It is the ratio of the ranges, 15.5 against 1.3
   points, and the sentences now say spread.
5. **Values recomputed from the run records.** Every table was recomputed
   from the per-run metric files. Fifteen cells were mis-rounded or used a
   different spread definition. Table 4's accuracy standard deviations are
   0.059, 0.043, 0.052 and 0.053 (previously 0.063, 0.046, 0.055 and 0.058).
   The 60-epoch ± in Table 6 now uses, like the 30-epoch rows and the caption,
   the standard deviation across folds of the per-fold seed means (0.034,
   0.031 and 0.035 for the hybrid, the baseline and the depth-matched control).
   Single values in Tables 5, 6, 8, 11 and 12 were rounding errors. In the
   text, the UrbanSound8K fold spread is 15.5 points (15.45; previously 15.4),
   the depth term with the ablated arm at its own rate 7.98 points (previously
   7.97), and on ESC-50 at 60 epochs the detectable difference is 4.5–5.2
   points (previously 4.6–5.2) and the fold share 78–94% (previously 79–94%).
   §4.3 and the Table 7 caption no longer say that the per-class standard
   deviations exceed the architectural differences by an order of magnitude.
   They exceed them in every class, and the largest are seven to eight times
   the largest difference. The Figure 4 caption now names the largest
   confusions; *drilling*, which it listed, is rarely confused. No conclusion
   changes.
6. **Reference [3].** The Introduction said that the Sounds of New York City
   project deployed more than sixty sensors. The author's version of the
   cited article reports 45, so the sentence no longer gives a number.
7. **Power with unlimited repetition.** §4.1 and the abstract gave 27% as the
   largest power any number of repeated runs could reach on UrbanSound8K.
   That is the one-tailed value (27.50%); the standard two-sided power is
   27.54%, so both now say 28%.

Three additions answer questions a journal reader is likely to ask:

- **Accuracy of 76–77% where others report above 90%.** A new paragraph in
  §4.1 explains the gap. The hybrids reporting 92–93% used one random split or
  did not state the split [13], [14]. Six ImageNet-pretrained networks
  evaluated both ways scored 97–98% under random splitting and 75–81% on the
  official folds [16], the range of our from-scratch arms, and random splitting
  hid most of the fold variance that decides this comparison.
- **URBAN-SED.** §3.2 now cites and distinguishes URBAN-SED [56], the closest
  existing synthetic urban corpus: 10,000 soundscapes of one to nine events at
  6–30 dB, against US8K-Poly's one to four events of distinct classes at
  0–20 dB without pitch shifting or time stretching. The Limitations note that
  the comparison was not repeated on it.
- **Recent work.** Seven references from 2025 and 2026 are added (minor
  comment 2), and Table 1 gains three rows (minor comment 3).

Four further additions use the existing runs and need no new training:

- **Equivalence (§3.4, §4.1, Table 5).** A non-significant difference is not
  evidence that two arms are the same, so the corrected t distribution is also
  read as a posterior, as in the Bayesian correlated t-test (new reference [61],
  Benavoli et al., 2017; references [61]–[63] become [62]–[64]). Table 5 gives,
  for each pair, the probability that the difference exceeds one macro-F1 point
  either way or lies within it. With three seeds the hybrid and the baseline
  lie within one point with probability 0.40; no pair reaches 0.95 for any
  verdict, so UrbanSound8K shows neither a difference nor an equivalence.
- **Which clips each arm gets wrong (§4.3).** Two architectures trained with
  the same seed label 15.9% of test clips differently, two seeds of one
  architecture 12.5%, a gap that holds on every fold (corrected p < 0.001).
  Averaging the hybrid's and the baseline's class probabilities scores 0.790,
  the same as averaging two seeds of the hybrid,
  so the disagreement is not complementary.
- **Learning curves (Figure 3, lower panels).** Mean ESC-50 validation curves
  at both budgets: in the 60-epoch runs the hybrid leads every arm until epoch
  45 and all four end within 1.0 point, which shows the convergence
  explanation of §4.2 directly.
- **A checklist (Table 13, §5)** of what an architectural comparison on a
  fold-based audio benchmark needs, each requirement tied to a result in the
  paper and marked as met, partly met or not met by this study.

To stay within 8,000 words the Word version condenses §4.2, §4.6 and the
Discussion and drops the roadmap paragraph of the introduction; the numbers
taken out of the text remain in Table 11 and in the limitations.

---

## Suggested journals

Thank you. Comment 7 was resolved by removing the latency claim rather than
by measuring latency on an edge device. Our first choice therefore follows
the reviewer's suggested route: *Applied Acoustics*.
