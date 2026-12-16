# Multi-Class Urban Sound Event Classification for Noise Monitoring Using CNN–Transformer Hybrids

**BCSE316L — Design of Smart Cities** · Slot G2+TG2 · AY 2026–27
Madhur Yadav

Reference implementation and manuscript for a study of CNN–Transformer hybrids
on urban sound event classification, evaluated across four datasets with a
depth-matched control and a deterministic cost axis.

The deliverable of record is **`report/manuscript.pdf`**.

---

## The finding

The assigned catalogue entry proposes a CNN–Transformer hybrid evaluated by
accuracy on UrbanSound8K/ESC-50 against a plain CNN. Run as specified, that
comparison does not return an interpretable answer — but not because the
architectures are equivalent. **Benchmark choice determines whether the
architecture question is answerable at all.**

The same four arms, the same front-end, the same protocol:

Each arm at its selected learning rate (ESC-50: 3 seeds per fold):

| | UrbanSound8K (10 folds) | ESC-50 (5 folds × 3 seeds) |
|---|---:|---:|
| Fold-difficulty spread | **15.4** pts | 8.8 pts |
| Architectural spread | 1.3 pts | 5.7 pts |
| Hybrid's standardised effects (d_z) | ≤ 0.48 | 1.57–2.39 |
| Significant, uncorrected paired *t* | no (p = 0.162–0.987) | yes (p = 0.006–0.025) |
| Significant, fold-corrected + Holm | no (p = 1.00) | **no** (p = 0.09–0.16) |
| Hybrid first on | — | every fold; 14 of 15 runs |

On UrbanSound8K the benchmark's own variance is about twelve times the effect
being measured. Once the test accounts for the training data that
cross-validation folds share (Nadeau–Bengio corrected resampled *t*-test), no
number of repeated runs could lift power above 27%: every observed effect
(d_z ≤ 0.48) sits below the floor of 0.99 that repetition cannot cross. On
ESC-50 the hybrid leads on every fold with standardised effects 3–5× larger,
but at five folds nothing survives correction. Seeds average out the seed
noise (1.4–2.2 pts) but add no folds, so differences below 4.3–7.3 points stay
out of reach. The learning rate is a bigger lever than the architecture: run
at the hybrid's rate instead of its own, the ablated arm loses 6.2 points and
*appears* significantly worse (Holm p = 0.043). A field that draws architectural conclusions
one benchmark at a time, with the uncorrected tests that are standard practice,
can obtain opposite answers to the same question.

Two further results follow from the design:

- **Attention is real, but smaller than an ablation implies.** A depth-matched
  control (`hybrid_ffn`) keeps the encoder stack and its parameter count and
  replaces only the attention sublayer with the identity. On the polyphonic
  benchmark it splits the hybrid's 12.07-point lead over the naive ablation into
  **+8.53 for depth** and **+3.54 for attention** (pooled seed s.d. 0.67). An
  ablation that removes both overstates attention by about 3.4×. Retraining the
  ablated arm at its own rate (1e-3) moves it only +0.56 points (0.7326), so the
  split becomes +7.97 / +3.54 and the overstatement 3.3×.
- **Real sensor audio orders the arms differently.** On SONYC-UST the
  depth-matched arm falls *below* the plain CNN while the full hybrid sits above
  it, so the hybrid's advantage there is not a capacity effect. The synthetic and
  real benchmarks disagree about the mechanism — which is itself the argument
  against reporting either alone.

SDG linkage: **SDG 11** (Target 11.6) and **SDG 3** (Target 3.9).

---

## Results

Macro-F1 over official folds (UrbanSound8K; ESC-50 with 3 seeds per fold),
macro-AUPRC over 3 seeds (US8K-Poly), micro-AUPRC on the verified evaluation
split (SONYC-UST, 1 run). ESC-50 ± is the s.d. across folds of the per-fold
seed means; every arm there is at its selected rate (`hybrid_noattn` 1e-3,
0.5635 ± 0.0475 at the shared 3e-4).

| Arm | US8K (10) | ESC-50 (5×3) | US8K-Poly (3) | SONYC (1) |
|---|---:|---:|---:|---:|
| `cnn` | 0.7725 ± 0.0528 | 0.6101 ± 0.0322 | 0.8223 ± 0.0046 | 0.7383 |
| `hybrid` | **0.7820** ± 0.0481 | **0.6520** ± 0.0332 | **0.8477** ± 0.0107 | **0.7460** |
| `hybrid_ffn` (depth-matched) | 0.7727 ± 0.0489 | 0.5950 ± 0.0505 | 0.8123 ± 0.0027 | 0.7269 |
| `hybrid_noattn` (ablation) | 0.7688 ± 0.0383 | 0.6253 ± 0.0413 | 0.7270 ± 0.0089 | 0.7181 |

A frozen AudioSet-pretrained AST with a linear probe — 0.01 M trainable
parameters — reaches **0.8266 ± 0.0480** macro-F1 on UrbanSound8K folds 1–5,
ahead of every arm trained here by 4.52–6.10 points (p = 0.002–0.014) at roughly
fifteen times the MACs. Its gain correlates with fold difficulty (r = +0.957)
and inversely with the hybrid's per-class F1 (r = −0.716): it rescues
`air_conditioner` (+18.4) and `engine_idling` (+10.9) but *loses* on `drilling`
(−4.5) and `car_horn` (−4.0). Pretraining does not reduce fold variance.

A frozen pretrained **CNN14** (PANNs, 16 kHz, its own front-end, 0.02 M
trainable) does better still: **0.8547 ± 0.0397**, +7.33 to +8.91 points over
the from-scratch arms (uncorrected p = 0.010–0.029, but Holm after fold
correction 0.096–0.136), and +2.81 over the AST probe (corrected p = 0.354,
unresolved) at **7.99 GMACs**, a thirteenth of AST's. It does not lose on
`drilling` or `car_horn`, so the AST probe's losses there belong to that
pipeline, not to pretraining. Its 80.8 M parameters are 24× the hybrid's.
Analysis: `scripts/cnn14_analysis.py`.

Fed its **native 16 kHz filterbank**, the AST probe reaches **0.8526 ± 0.0552**:
+2.60 over the shared front-end (ahead on 5/5 folds, corrected p = 0.059),
+7.12 to +8.69 over the from-scratch arms (Holm after fold correction
0.002–0.011), and −0.21 against CNN14 (corrected p = 0.935). CNN14's lead was
the front-end; on their own inputs the two backbones are level, CNN14 at a
thirteenth of the computation. The AST losses on `drilling` (−1.2) and
`car_horn` (−2.8) shrink but persist. Analysis: `scripts/ast_native_analysis.py`.

AST is compared on folds 1–5 only. Those folds are harder than 6–10, so pitting
an n=5 result against 10-fold means would inflate its margin by about a point.

### Two statistical caveats that must travel with these numbers

1. **The exact Wilcoxon test cannot return significance at n ≤ 5.** Its smallest
   attainable two-sided p is 2/2ⁿ — 0.0625 at n=5, 0.125 at n=4. Every ESC-50 and
   AST comparison sits at that floor by construction; the paired *t*-test is the
   operative statistic there.
2. **No learning rate is neutral across arms.** Optimum spreads are 2.3 points
   for `cnn`, 7.1 for `hybrid`, 3.3 for `hybrid_ffn`, 7.3 for `hybrid_noattn`,
   and the arms peak at opposite ends of the range — `hybrid` at 1e-4, degrading
   monotonically, `hybrid_noattn` at 1e-3, `cnn` and `hybrid_ffn` at 3e-3.

### Cost

Parameters and MACs, at 4 s. **These — not wall-clock latency — are the cost
axis.** The development laptop's clock collapses under sustained load: session
means for the same models differ by up to 6×, within-session s.d. reaches 23% of
the mean, and one re-profiling run returned 4002 ± 5481 ms at a drift ratio of
0.4, which the profiler's detector rejects. The manuscript tabulates measured
latency for completeness with an explicit warning that it must not be used to
The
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
| `ast_frozen` | 86.19 | 103.35 |

---

## Datasets

| Dataset | Task | Where |
|---|---|---|
| UrbanSound8K | 10-class single-label, 10 official folds | Zenodo record 1203745 → `data/UrbanSound8K` |
| ESC-50 | 50-class single-label, 5 official folds | `karolpiczak/ESC-50` → `data/ESC-50` |
| SONYC-UST v2.3 | 8 coarse multi-label, real sensor audio | Zenodo record 3966543 → `data/sonyc-ust` |
| US8K-Poly | 10-class multi-label, controlled polyphony | [doi:10.5281/zenodo.25285684](https://doi.org/10.5281/zenodo.25285684), or generate locally → `data/us8k-poly` |

```bash
python scripts/download_data.py --dataset us8k  --yes
python scripts/download_data.py --dataset esc50 --yes
python scripts/download_data.py --dataset sonyc --parts annotations taxonomy --yes
python scripts/download_data.py --dataset sonyc --parts audio-0 ... audio-18 --yes
python scripts/make_polyphonic.py --out data/us8k-poly
```

Official folds are **never** reshuffled — clips cut from the same source
recording share a fold, and a random split leaks near-duplicates into the test
set. US8K-Poly partitions its source clips by UrbanSound8K fold *before* mixing,
so no source recording is heard in more than one split; generation is seeded, so
the benchmark is reproducible bit-for-bit.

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
  significance.py     paired tests, CIs, effect sizes, post-hoc power
  fold_corrected_tests.py  Nadeau–Bengio corrected t-test, Holm, sensitivity (MDE)
  make_report_tables.py  results/*.json -> LaTeX tables + figures
  check_tex.py        report structure + citation + recency audit
  ast_folds.sh        one AST fold per process, 3 attempts each
  ast_supervisor.sh   stall watchdog over ast_folds.sh
report/
  manuscript.tex      the paper — the deliverable of record
  review1.tex         Review-1 report (+ review1_landscape.tex); shares
                      review1_body.tex, which carries a final-results addendum
  datasets.tex        dataset description document
  main.tex            superseded early draft of the Review-1 report
  da1_slides.tex, review1_slides.tex   presentation decks
  references.bib      peer-reviewed entries
  VERIFY.md           pre-submission checklist
RESUME.md             current project state, canonical numbers, gotchas
```

Model arms live in `src/models/registry.py`: `cnn_small`, `cnn`, `hybrid_tiny`,
`hybrid_small`, `hybrid`, `hybrid_large`, `hybrid_noattn`, `hybrid_ffn`, `ast`,
`ast_frozen`.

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

# evaluation, figures, LaTeX tables
python -m src.evaluate --checkpoint results_5fold/<run>/best.pt --plots
python scripts/make_report_tables.py
```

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

## Building the report

```bash
python scripts/check_tex.py
cd report && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

Or upload `report/` to Overleaf. `plainnat` is used, so no extra `.bst` is needed.
`manuscript.pdf` is 23 pages and compiles with no errors and no undefined
references; one pre-existing 1.48 pt overfull hbox remains.

---

## Status

The original study comprises 98 metric-bearing runs across four datasets, plus 8
early single-fold exploratory runs in `results/`. The runs requested by the
December reviewer report are queued in `jobs/revision_queue.txt` and run by
`scripts/job_queue.py`; see `RESUME.md` for their status, the canonical numbers
and the environment gotchas.

Not done, and stated as such in the manuscript:

- **No latency.** No fixed-clock target or embedded device was available, so
  the cost axis is parameters and MACs and the manuscript reports no latency.
- **SONYC-UST is a single run per arm**, not a seed sweep, so its 2.8-point
  spread carries no variance estimate.
- **US8K-Poly polyphony breakdowns are single-seed**, and captioned as such.
- **One seed per fold on UrbanSound8K** (three seeds per fold queued). ESC-50
  now has three seeds per fold; there the five-fold partition, not the number
  of runs, is the binding constraint.
- **Learning rate was tuned per architecture on UrbanSound8K only.** ESC-50
  now runs every arm at its selected rate. On US8K-Poly the ablated arm at
  1e-3 gains only +0.56 macro-AUPRC (within seed noise), so the decomposition
  stands. On SONYC-UST it gains +0.62 micro-AUPRC (0.7243) and stays last. Only
  on ESC-50 did the shared rate matter (6.2 pts). Rates were not retuned per
  benchmark.
- **US8K-Poly is unevenly converged at 30 epochs.** The hybrid had plateaued
  while the other three arms were still rising, which favours the hybrid.
- **The main AST rows use the shared 22.05 kHz front-end,** which understates
  that probe by 2.6 points; the native-input rerun is reported beside them.
