# What the Benchmark Can Resolve: A Multi-Dataset Reassessment of CNN–Transformer Hybrids for Urban Sound Event Classification

**BCSE316L — Design of Smart Cities** · Slot G2+TG2 · AY 2026–27
Madhur Yadav

Course project: *Multi-Class Urban Sound Event Classification for Noise
Monitoring Using CNN–Transformer Hybrids*.

Reference implementation, run records and analysis scripts for a study of
CNN–Transformer hybrids on urban sound event classification, evaluated on four
datasets with two depth-matched controls and a deterministic cost axis.

The manuscript is under peer review and is not part of this repository while
it is; it will be added once published. Every number it reports can be
regenerated from the run records here (`results_*/*/metrics.json`) with the
scripts listed under [Analyses behind the paper](#analyses-behind-the-paper).

---

## The finding

The course brief proposes a CNN–Transformer hybrid, scored by accuracy on
UrbanSound8K and ESC-50 against a plain CNN. Run under one recipe on four
datasets, with controls that separate the encoder's depth from its
self-attention, that comparison has no single answer: **the ranking depends
on the benchmark and on the training budget more than on the architectures
themselves.**

Five arms share the log-mel input, the training recipe and the statistics:

| Arm | Encoder | Params (M) |
|---|---|---:|
| `cnn` | none: 4 convolutional blocks, 64–512 channels | 4.69 |
| `hybrid` | 3 convolutional blocks, then 4 transformer layers (d = 256, 4 heads, FFN 512) | 3.39 |
| `hybrid_noattn` | the hybrid's front-end with no encoder (the usual ablation) | 1.28 |
| `hybrid_ffn` | depth-matched control: 4 layers with self-attention replaced by the identity, FFN 1024 | 3.39 |
| `hybrid_ffn512` | narrow control: the same at the hybrid's own FFN width of 512 | 2.34 |

**UrbanSound8K cannot rank them.** Over the ten official folds (seeds 1, 2 and
42 for all five arms) no pair differs
significantly, and none can be shown to be equivalent. The paired difference
between two arms moves from fold to fold with a standard deviation of 0.8–3.4
macro-F1 points, while the largest mean difference is 1.3. Every standardised
effect is |d_z| ≤ 0.48, below the d_z of 0.99 that ten folds can resolve
however often they are repeated; in points, ten folds detect 3.3–5.1 at 80%
power. After the Nadeau–Bengio correction for overlapping training sets and
Holm adjustment, every p is 1.00. Read as a posterior (the Bayesian correlated
t-test), the hybrid and the baseline lie within one point of each other with
probability 0.40. The seed alone has a within-fold standard deviation of
1.8–2.8 points, and the hybrid ranks first of the five arms in only 9 of 30
fold–seed runs, against 6 expected by chance
(`scripts/seed_fold_analysis.py us8k`, `scripts/fold_corrected_tests.py`).

The arms are not interchangeable clip by clip: with the same seed, two
architectures label 14.9% of test clips differently, against 11.9% for two
seeds of one architecture (corrected p < 0.001). Yet averaging the hybrid's
and the baseline's class probabilities gives 0.790 macro-F1, the same as
averaging two seeds of the hybrid (`scripts/clip_agreement.py`).

**The hybrid converges sooner, not higher.** Every arm was retrained for 60
epochs instead of 30, all else equal:

| | 30 epochs | 60 epochs |
|---|---|---|
| ESC-50 macro-F1, hybrid / CNN (5 folds × 3 seeds) | **0.652** / 0.610 | 0.713 / **0.719** |
| ESC-50 folds on which the hybrid ranks first of five | 5 of 5 | 0 of 5 |
| US8K-Poly macro-AUPRC, hybrid / CNN (3 seeds) | **0.848** / 0.822 | 0.856 / **0.862** |
| US8K-Poly seeds on which the hybrid beats the CNN | 3 of 3 | 0 of 3 |
| UrbanSound8K macro-F1, hybrid / CNN (10 folds, seed 42) | **0.782** / 0.773 | 0.784 / **0.797** |
| UrbanSound8K folds on which the hybrid ranks first of four | 5 of 10 | 3 of 10 |
| SONYC-UST micro-AUPRC, hybrid / CNN (30: 1 run; 60: 3 seeds) | **0.746** / 0.738 | **0.772** / 0.771 |
| SONYC-UST macro-AUPRC, hybrid / CNN | **0.629** / 0.609 | 0.622 / **0.632** |

In the 60-epoch ESC-50 runs the hybrid led every other arm on validation until
epoch 45, all five finished within 1.2 points, and the one difference that
survives correction there runs the other way: the depth-matched control leads
the hybrid on every fold, by 0.92 points (Holm-adjusted p = 0.014;
`scripts/learning_curves.py`, `scripts/seed_fold_analysis.py esc50_e60`).

On UrbanSound8K the means move the same way, but no pair differs significantly
at either budget (corrected p ≥ 0.20 at 60 epochs), nor does the change between
them (corrected p = 0.056 for the hybrid against the CNN; `scripts/fold_corrected_tests.py`).

**What the encoder adds depends on the data.** The two controls split the
hybrid's lead over the ablation into a depth term and an attention term,
paired by seed (`scripts/decomposition.py`); each range spans the two
controls.

- *US8K-Poly (synthetic polyphony).* Depth carries most of it: 7.78–8.53
  macro-AUPRC points against 3.54–4.29 for attention at 30 epochs, and
  4.97–5.42 against 1.25–1.71 at 60. With the ablated arm retrained at its own
  learning rate the depth term is 7.22–7.98 and 3.72–4.18. An ablation that
  removes the whole encoder therefore credits attention with what depth did.
- *SONYC-UST (real sensor recordings).* The reverse: all three arms without
  attention score below the plain CNN at both budgets, so depth alone does not
  help, and most of the encoder's AUPRC contribution comes with attention
  (all of it at 60 epochs, where both depth terms are negative). Even so it
  only brings the hybrid level with the CNN: a paired bootstrap over the 664
  test clips puts zero inside the 95% interval for hybrid − CNN on both AUPRC
  metrics at both budgets (`scripts/sonyc_bootstrap.py`).

**Pretraining outweighs architecture.** On UrbanSound8K folds 1–5 a frozen
AudioSet transformer with a linear head beats every from-scratch arm on every
fold, by 4.5–6.1 macro-F1 points, and the same backbone on its native input,
or fine-tuned, beats all five by 7.1–10.7 points with significance that
survives correction (see [Results](#results)).

**Learning rate is not neutral either.** Rates were selected per architecture
on UrbanSound8K fold 1. On ESC-50 at 30 epochs, running the ablated arm at the
hybrid's rate instead of its own cost it 6.2 points and more than tripled the
hybrid's margin over it (2.67 to 8.85 points), significant by the corrected
test before Holm adjustment (p = 0.014; 0.058 after). At 60 epochs the same
change cost 1.2 points on ESC-50 and on US8K-Poly, while on SONYC-UST (one
run) the shared rate was the better one, by 1.5 micro-AUPRC points; at 30
epochs it cost under one point on US8K-Poly and SONYC-UST.

SDG linkage: **SDG 11** (Target 11.6) and **SDG 3** (Target 3.9).

---

## Results

All at the main 30-epoch budget. Macro-F1 over official folds (UrbanSound8K with 1 and 3 seeds per fold; ESC-50 with 3),
macro-AUPRC over 3 seeds (US8K-Poly), micro-AUPRC on the verified evaluation
split (SONYC-UST, 1 run). With 3 seeds, ± is the s.d. across folds of the per-fold
seed means; every arm there is at its selected rate (`hybrid_noattn` 1e-3,
0.5635 ± 0.0475 at the shared 3e-4). The narrow control was trained with seed
42 only on UrbanSound8K.

| Arm | US8K (10) | US8K (10×3) | ESC-50 (5×3) | US8K-Poly (3) | SONYC (1) |
|---|---:|---:|---:|---:|---:|
| `cnn` | 0.7725 ± 0.0528 | 0.7674 ± 0.0527 | 0.6101 ± 0.0322 | 0.8223 ± 0.0046 | 0.7383 |
| `hybrid` | **0.7820** ± 0.0481 | **0.7781** ± 0.0407 | **0.6520** ± 0.0332 | **0.8477** ± 0.0107 | **0.7460** |
| `hybrid_ffn` (depth-matched) | 0.7727 ± 0.0489 | 0.7735 ± 0.0377 | 0.5950 ± 0.0505 | 0.8123 ± 0.0027 | 0.7269 |
| `hybrid_noattn` (ablation) | 0.7688 ± 0.0383 | 0.7760 ± 0.0421 | 0.6253 ± 0.0413 | 0.7270 ± 0.0089 | 0.7181 |
| `hybrid_ffn512` (narrow control) | 0.7787 ± 0.0389 | — | 0.5923 ± 0.0444 | 0.8048 ± 0.0059 | 0.7294 |

A frozen AudioSet-pretrained AST with a linear probe — 0.01 M trainable
parameters — reaches **0.8266 ± 0.0480** macro-F1 on UrbanSound8K folds 1–5,
ahead of every arm trained here by 4.52–6.10 points (p = 0.002–0.014) at roughly
sixteen times the MACs; after fold correction and Holm adjustment over the five
arms, only its gain over the ablated arm stays below 0.05 (p = 0.021; 0.063
for the other four). Its score tracks fold difficulty (r = +0.953 with the
from-scratch fold mean) while its gain stays nearly constant (+3.7 to +8.0
points), and its per-class gain runs inversely to the hybrid's per-class F1
(r = −0.716): it rescues
`air_conditioner` (+18.4) and `engine_idling` (+10.9) but *loses* on `drilling`
(−4.5) and `car_horn` (−4.0). Pretraining does not
measurably reduce fold variance (Pitman–Morgan p ≥ 0.119 on folds 1–5).

A frozen pretrained **CNN14** (PANNs, 16 kHz, its own front-end, 0.02 M
trainable) does better still: **0.8547 ± 0.0397**, +7.33 to +8.91 points over
the from-scratch arms (uncorrected p = 0.010–0.029, but Holm after fold
correction 0.120–0.181), and +2.81 over the AST probe (corrected p = 0.354,
unresolved) at **7.99 GMACs**, a thirteenth of AST's. It is level on
`drilling` and `car_horn` (+0.2 and −0.2), so the AST probe's losses there belong to that
pipeline, not to pretraining. Its 80.8 M parameters are 24× the hybrid's.
Analysis: `scripts/cnn14_analysis.py`.

Fed its **native 16 kHz filterbank**, the AST probe reaches **0.8526 ± 0.0552**:
+2.60 over the shared front-end (ahead on 5/5 folds, corrected p = 0.059),
+7.12 to +8.69 over the from-scratch arms (Holm after fold correction
0.002–0.021), and −0.21 against CNN14 (corrected p = 0.935). CNN14's lead was
the front-end; on their own inputs the two backbones are level, CNN14 at a
thirteenth of the computation. The AST losses on `drilling` (−1.2) and
`car_horn` (−2.8) shrink but persist. Analysis: `scripts/ast_native_analysis.py`.

**Fully fine-tuned** on that native input (86.19 M trainable, 15 epochs, lr 1e-5,
batch 2), the AST reaches **0.8722 ± 0.0472**: +9.08 to +10.66 over the
from-scratch arms (Holm after fold correction ≤ 0.007), but only +1.96 over its
own frozen probe (corrected p = 0.241) and +1.75 over CNN14 (p = 0.484), neither
resolved. `car_horn` becomes a gain (+5.1 over the hybrid); `drilling` does not
(−2.2). Config `configs/ast_ft_native_us8k.yaml`; analysis
`scripts/ast_ft_analysis.py`.

The pretrained references were run on folds 1–5 only, so they are compared
with the from-scratch arms on those same folds, where each arm scores within a
point of its ten-fold mean.

### Two statistical caveats that must travel with these numbers

1. **The exact Wilcoxon test cannot return significance at n ≤ 5.** Its smallest
   attainable two-sided p is 2/2ⁿ — 0.0625 at n=5, 0.125 at n=4. Every ESC-50 and
   AST comparison sits at that floor by construction; the paired *t*-test is the
   operative statistic there.
2. **No learning rate is neutral across arms.** In the 20-epoch sweep on
   UrbanSound8K fold 1 the optimum spreads are 2.3 points for `cnn`, 7.1 for
   `hybrid`, 3.3 for `hybrid_ffn`, 2.3 for `hybrid_ffn512` and 7.3 for
   `hybrid_noattn`, and the arms peak at opposite ends of the range — `hybrid`
   at 1e-4, degrading monotonically, `hybrid_noattn` and `hybrid_ffn512` at
   1e-3, `cnn` and `hybrid_ffn` at 3e-3.

### Cost

Parameters and MACs, at 4 s. **These — not wall-clock latency — are the cost
axis.** The development laptop's clock collapses under sustained load: session
means for the same model and settings differ by up to 11.8× (the hybrid on a
4 s clip: 1430 ms in one session, 121 ms in another), within-session s.d. reaches
58% of the mean even in runs that pass the drift check, and one re-profiling run returned 4002 ± 5481 ms at a drift ratio of
0.4, which the profiler's detector rejects. The
manuscript reports no latency at all; following the December reviewer report the
latency column was removed and "Cost-Aware" dropped from the title. **No
real-time factor is claimed anywhere**, and the "RTF 5.13" figure that
circulated in earlier notes is withdrawn.

| Arm | Params (M) | GMACs / 4 s clip |
|---|---:|---:|
| `cnn` | 4.69 | 8.96 |
| `hybrid` | 3.39 | 6.62 |
| `hybrid_ffn` | 3.39 | 6.62 |
| `hybrid_noattn` | 1.28 | 6.53 |
| `hybrid_ffn512` | 2.34 | 6.57 |
| `ast_frozen` | 86.19 | 103.35 |
| `cnn14_frozen` | 80.77 | 7.99 |

---

## Datasets

| Dataset | Task | Where |
|---|---|---|
| UrbanSound8K | 10-class single-label, 10 official folds | Zenodo record 1203745 → `data/UrbanSound8K` |
| ESC-50 | 50-class single-label, 5 official folds | `karolpiczak/ESC-50` → `data/ESC-50` |
| SONYC-UST v2.3 | 8 coarse multi-label, real sensor audio | Zenodo record 3966543 → `data/sonyc-ust` |
| US8K-Poly | 10-class multi-label, 1–4 events with exact timing | [doi:10.5281/zenodo.25285684](https://doi.org/10.5281/zenodo.25285684), or generate locally → `data/us8k-poly` |

```bash
python scripts/download_data.py --dataset us8k  --yes
python scripts/download_data.py --dataset esc50 --yes
python scripts/download_data.py --dataset sonyc --parts annotations taxonomy --yes
python scripts/download_data.py --dataset sonyc --parts audio-0 ... audio-18 --yes
python scripts/make_polyphonic.py --out data/us8k-poly
```

Official folds are **never** reshuffled. They keep the excerpts of a source
recording together: only five of UrbanSound8K's 1,297 recordings occur in two
folds, always under different labels, so 1.7% of test clips share a recording
with training, against 96% under a random 80/20 split
(`scripts/split_leakage.py`). US8K-Poly partitions its source clips by
UrbanSound8K fold *before* mixing, so no test recording is heard in training or
validation; one recording (180937) reaches both training and validation, under
different labels. Generation is seeded, so the benchmark is reproducible
bit-for-bit.

US8K-Poly's onsets are random, so the events of a soundscape need not overlap.
The overlap analysis groups clips by maximum polyphony, the greatest number of
events active at once, computed from the annotated timing
(`scripts/poly_overlap_budget.py --by peak`). The annotations' `polyphony`
column counts events, not overlap.

The SONYC audio download is slow — the Zenodo host throttles to around
0.04 MB/s, and the full 13.7 GB took repeated resumed sessions across 19 shards.
`download_data.py` records a completion marker per shard so a resumed run does
not re-fetch what is already unpacked.

---

## Layout

```
configs/            experiment configs; base.yaml holds the shared recipe
src/
  features.py         log-mel front-end, SpecAugment, mixup
  datasets/           urbansound8k, esc50, sonyc, polyphonic, synthetic
  models/             cnn_baseline, cnn_transformer, ast_transfer, registry
  engine.py           shared train / eval loops
  metrics.py          single-label and multi-label metrics
  analysis.py         per-class, polyphony and correlation breakdowns
  profile_model.py    params, MACs, latency (with clock-drift detection)
  plots.py            report figures
  train.py            training entry point
  evaluate.py         checkpoint evaluation
  inference.py        single-clip prediction
scripts/
  smoke_test.py       end-to-end verification, no downloads needed
  download_data.py    fetch UrbanSound8K / ESC-50 / SONYC-UST
  make_polyphonic.py  generate US8K-Poly from UrbanSound8K sources
  dataset_stats.py    dataset description numbers from the real annotations
  run_queue.py        serialised run queue, --skip-existing on by default
  lr_sweep.py         learning-rate sensitivity sweep
  significance.py     paired tests, CIs, effect sizes
  fold_corrected_tests.py  Nadeau–Bengio corrected t-test, Holm, sensitivity (MDE)
  seed_fold_analysis.py  seeds x folds: variance split, corrected tests, equivalence
  clip_agreement.py   which test clips each arm gets wrong; averaged outputs
  learning_curves.py  ESC-50 validation curves at 30 and 60 epochs
  budget_analysis.py  30 against 60 epochs per arm; the ablated arm at its own rate
  esc50_tuning.py     per-arm learning rates on ESC-50, chosen on validation, and the tests at them
  decomposition.py    depth and attention terms on US8K-Poly and SONYC-UST, by seed
  poly_overlap_budget.py  US8K-Poly margins by event overlap, clip bootstrap
  sonyc_bootstrap.py  paired clip bootstrap on SONYC-UST
  cnn14_analysis.py, ast_native_analysis.py, ast_ft_analysis.py
                      the pretrained references against the five arms
  lr_pilot.py         the 50-epoch learning-rate selection pilot
  split_leakage.py    source recordings shared across folds and splits
  job_queue.py        runs jobs/revision_queue.txt, the revision runs and their commands
  check_schedules.py  flags any run that stopped before the end of its schedule
  make_report_tables.py  results/*.json -> LaTeX tables + figures
  check_tex.py        report structure + citation + recency audit
  ast_folds.sh        one AST fold per process, 3 attempts each
  ast_supervisor.sh   stall watchdog over ast_folds.sh
report/
  figures/, tables/   figures and LaTeX tables generated from the run records
  review1.tex         Review-1 report (+ review1_landscape.tex); shares
                      review1_body.tex, which carries a final-results addendum
  datasets.tex        dataset description document
  main.tex            superseded early draft of the Review-1 report
  da1_slides.tex, review1_slides.tex   presentation decks
  references.bib      peer-reviewed entries
  VERIFY.md           pre-submission checklist
RESUME.md             project state and environment notes
```

Model arms live in `src/models/registry.py`: `cnn_small`, `cnn`, `hybrid_tiny`,
`hybrid_small`, `hybrid`, `hybrid_large`, `hybrid_noattn`, `hybrid_ffn`,
`hybrid_ffn512`, `hybrid_conformer`, `ast`, `ast_frozen`, `ast_native`,
`ast_frozen_native`, `cnn14_frozen`.

---

## Setup

```bash
pip install -r requirements.txt
python scripts/smoke_test.py
```

Verified on an RTX 3050 6 GB with `torch 2.14.0+cu130`: roughly 0.7 min per
UrbanSound8K epoch at batch 64 with AMP, about 3.0 GB peak VRAM. Keep
`num_workers` at 2 — the commit limit is tight, and 6 workers killed a run.

## Running

```bash
# single run (note the flag is --test-fold, not --fold)
python -m src.train --config configs/us8k_hybrid.yaml --test-fold 1
python -m src.train --config configs/sonyc_hybrid.yaml

# queued grids
python scripts/run_queue.py --config configs/us8k_gpu.yaml \
    --models cnn hybrid hybrid_ffn hybrid_noattn \
    --folds 1 2 3 4 5 6 7 8 9 10 --epochs 30 --out results_5fold
python scripts/run_queue.py --config configs/poly_gpu.yaml \
    --models cnn hybrid hybrid_ffn hybrid_noattn --epochs 30 --out results_poly
python scripts/lr_sweep.py

# cost profile and statistics
python -m src.profile_model --clip-seconds 4 --runs 100
python scripts/significance.py --results results_5fold
python scripts/seed_fold_analysis.py us8k        # also esc50, esc50_e60
python scripts/clip_agreement.py --json results_5fold_seeds/clip_agreement_us8k.json
python scripts/learning_curves.py --json results_esc50_e60/learning_curves_esc50.json

# evaluation, figures, LaTeX tables
python -m src.evaluate --checkpoint results_5fold/<run>/best.pt --plots
python scripts/make_report_tables.py
```

Every run reported in the paper trains for its whole schedule
(`--no-early-stop`) and is scored at its best validation epoch. The runs added
in revision, with their exact command lines, are listed in
`jobs/revision_queue.txt` and run by `scripts/job_queue.py`; runs that had
stopped early under the earlier early-stopping rule are kept in
`archive_early_stopped/` for comparison.

`run_queue.py --skip-existing` is on by default, so completed runs are skipped
and only unfinished ones re-run. It keeps each child's stderr in
`<out>/<run>.stderr`; earlier it discarded stderr, and four AST folds failed
with nothing but `exit 1` to go on.

### Running the AST arm

Set both of these, or `transformers` tries to fetch a CUDA kernel from the
Hugging Face Hub at first use and dies with
`Kernel repository 'kernels-community/activation' could not verify publisher
trust status`:

```bash
export DISABLE_KERNEL_MAPPING=1
export HF_HUB_OFFLINE=1
bash scripts/ast_folds.sh
```

`DISABLE_KERNEL_MAPPING=1` restores the module's original PyTorch forward — the
reference implementation — so numerics are unaffected. This is the right fix;
`trust_remote_code=True` would download and execute code the library itself
cannot verify.

`make_report_tables.py` writes `report/tables/*.tex` and the figures straight
from the run JSONs — no result in the report is hand-typed.

### Analyses behind the paper

Each script reads the run records and prints its tables; the record it saves
is listed beside it. The clip-level and per-class analyses also read the saved
test predictions (`predictions_test.npz`), which are kept for every run they
use. Checkpoints are not kept, apart from the demo model, which is also the
one `reviewer_fixes.py` reads for the attention statistics.

| Script | Saved record |
|---|---|
| `seed_fold_analysis.py us8k` / `esc50` / `esc50_e60` | `results_5fold_seeds/seed_fold_us8k.json`, `results_esc50_seeds/seed_fold_esc50.json`, `results_esc50_e60/seed_fold_analysis.json` |
| `significance.py --results results_5fold` (or `results_esc50`) | `significance.json` in that directory |
| `fold_corrected_tests.py` | printed only: corrected tests, Holm, detectable differences, the 60-epoch UrbanSound8K comparisons |
| `clip_agreement.py` | `results_5fold_seeds/clip_agreement_us8k.json` |
| `learning_curves.py` | `results_esc50_e60/learning_curves_esc50.json` |
| `budget_analysis.py` | `budget_analysis.json`, the same file in each `results_*_e60` directory |
| `esc50_tuning.py` | `results_esc50_tune/esc50_tuning.json` |
| `decomposition.py` | `results_poly_e60/decomposition.json` |
| `poly_overlap_budget.py --by count` / `--by peak` | `results_poly_e60/overlap_by_budget.json`, `overlap_by_peak.json` |
| `sonyc_bootstrap.py` | `results_sonyc_e60/sonyc_bootstrap.json` |
| `cnn14_analysis.py`, `ast_native_analysis.py`, `ast_ft_analysis.py` | the `*_analysis.json` in `results_cnn14`, `results_ast_native`, `results_ast_ft` |
| `lr_sweep.py`, `lr_pilot.py` | `results_lrsweep/lr_sweep.json`, `results_lrpilot_full/lr_pilot.json` |
| `split_leakage.py` | `results_5fold/split_leakage.json` |

The paper's Figures 2, 3 and 5 are drawn from the same records by
`scripts/figures/make_fig2.py`, `make_fig3.py` and `make_fig5.py` (PGFPlots;
they need `pdflatex` and `pdftoppm`), and Figure 4 by `scripts/make_figures.py`.
The rendered files go to `report/figures/paper/`, which is not tracked.

## Building the report

The manuscript and its Word and LaTeX sources are withheld while the paper is
under review. `make_report_tables.py` still writes the LaTeX tables in
`report/tables/` and the figures in `report/figures/` from the run records.

---

## Status

Third revision, January 2027. The second review asked for runs trained to
the end of their schedule, a narrow depth-matched control, more seeds on
SONYC-UST and the ablated arm at its own learning rate at 60 epochs. The third
asked for the 60-epoch condition on every UrbanSound8K fold, learning rates
tuned for each arm on ESC-50 and seeds 1 and 2 for the narrow control. All of
those runs are in the `results_*` directories, and `scripts/check_schedules.py`
confirms that every reported run trained for its whole schedule. The
Conformer-style hybrid (`hybrid_conformer`) got as far as its learning-rate
pilot (`results_conformer_lr/`) and was not pursued.

Not done, and stated as such in the paper:

- **No latency.** No fixed-clock target or embedded device was available, so
  the cost axis is parameters and MACs and the paper reports no latency; it
  gives an operation-count estimate for the Raspberry Pi 2B of the SONYC nodes.
- **UrbanSound8K at 60 epochs has one seed per fold** and covers four arms
  (not the narrow control). No pair differs significantly there either.
- **SONYC-UST has one run per arm at 30 epochs**; at 60 epochs every arm has
  three seeds (the ablated arm at its own rate, one).
- **Learning rates were selected on UrbanSound8K and ESC-50 only.** The main
  ESC-50 tables use the UrbanSound8K rates; `scripts/esc50_tuning.py` repeats
  ESC-50 with every arm at a rate selected on ESC-50's own validation folds
  (the hybrid keeps 3e-4, the other four arms take 1e-3). With those rates the
  hybrid's 30-epoch lead halves and at 60 epochs it is fourth of five, first
  on no fold. The rates were selected at 30 epochs; at 60, 1e-3 is worse than
  3e-4 for both depth-matched controls. On US8K-Poly and SONYC-UST only the
  ablated arm was retrained at its own 1e-3: it gains under one point at 30
  epochs on US8K-Poly (+0.56 macro-AUPRC) and SONYC-UST (+0.62 micro-AUPRC),
  and 1.24 macro-AUPRC points on US8K-Poly at 60 epochs, but loses 1.49
  micro-AUPRC points on SONYC-UST at 60 (one seed).
- **The main AST rows use the shared 22.05 kHz front-end,** which understates
  that probe by 2.6 points; the native-input rerun is reported beside them.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The licence
does not cover the datasets, which are not part of this repository and keep
their own terms: UrbanSound8K and the derived US8K-Poly benchmark are
CC BY-NC 3.0, ESC-50 is CC BY-NC, and SONYC-UST is distributed under the terms
of its Zenodo record. The demo checkpoint
`results_poly/poly_hybrid_seed42/best.pt` was trained on US8K-Poly, whose
licence permits non-commercial use only.
