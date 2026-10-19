# Multi-Class Urban Sound Event Classification for Noise Monitoring Using CNN–Transformer Hybrids

**BCSE316L — Design of Smart Cities** · Slot G2+TG2 · AY 2026–27
Team: Madhur Yadav

Reference implementation and Review-1 report for a multi-label urban noise
tagger that is evaluated on **quality and deployment cost together**, rather than
on accuracy alone.

---

## What this project is

The assigned catalogue entry proposes a CNN–Transformer hybrid evaluated by
accuracy on UrbanSound8K/ESC-50 against a plain CNN. The catalogue's own
reviewer note flags this as *Tier C — reframe first*, because those benchmarks
are saturated: the spread between a well-trained 2017 CNN and a 2023 transformer
is smaller than the spread caused by augmentation choices, so the comparison
cannot produce an interpretable result.

We follow that reframe **while keeping the assigned scope intact**:

- **Primary task** — multi-label tagging of the 8 coarse SONYC-UST v2 classes
  (overlapping, imbalanced, recorded by deployed sensors), scored by macro- and
  micro-AUPRC *against* parameters, MACs and on-device latency.
- **Sanity benchmark** — the original 10-class UrbanSound8K task under its
  mandatory 10-fold protocol, to prove the pipeline reproduces published numbers
  before any new claim is made.
- **Models** — the three named in the catalogue: VGG-style CNN baseline,
  CNN–Transformer hybrid, and AST transfer learning as an upper reference.

SDG linkage: **SDG 11** (Target 11.6, per-capita urban environmental impact) and
**SDG 3** (Target 3.9, illness from pollution).

---

## Layout

```
configs/            experiment configs; base.yaml holds the shared recipe
  base.yaml           shared front-end / optimiser / augmentation settings
  us8k_{cnn,hybrid}.yaml
  sonyc_{cnn,hybrid}.yaml
  smoke.yaml          synthetic-data end-to-end check
src/
  features.py         log-mel front-end, SpecAugment, mixup
  datasets/           UrbanSound8K, SONYC-UST, synthetic
  models/             CNN baseline, CNN–Transformer hybrid, AST arm, registry
  engine.py           shared train / eval loops
  metrics.py          single-label and multi-label metrics
  profile_model.py    params, MACs, latency (with clock-drift detection)
  plots.py            report figures
  train.py            training entry point
  evaluate.py         checkpoint evaluation
scripts/
  smoke_test.py       9-check end-to-end verification, no downloads needed
  download_data.py    fetch UrbanSound8K / SONYC-UST from Zenodo
  dataset_stats.py    dataset description numbers from the real annotations
  run_experiments.py  the full grid (10 folds / 3 seeds)
  make_report_tables.py  results/*.json -> LaTeX tables + trade-off figure
  check_tex.py        report structure + citation + recency audit
report/
  main.tex            the Review-1 report
  references.bib      36 peer-reviewed entries (15 marked seminal/exempt)
  VERIFY.md           pre-submission checklist — read this
```

---

## Setup

```bash
pip install -r requirements.txt
```

Verify the whole pipeline without downloading anything:

```bash
python scripts/smoke_test.py
```

Expected: `9/9 checks passed`.

## Datasets

| Dataset | Task | Where |
|---|---|---|
| UrbanSound8K | 10-class single-label, 10 official folds | request form at urbansounddataset.weebly.com → `data/UrbanSound8K` |
| SONYC-UST v2.3 | 8 coarse / 23 fine multi-label | Zenodo record 3966543 → `data/sonyc-ust` |

The UrbanSound8K folds are **never** reshuffled — clips cut from the same source
recording share a fold, and a random split leaks near-duplicates into the test
set.

## Running

```bash
# single run
python -m src.train --config configs/sonyc_hybrid.yaml
python -m src.train --config configs/us8k_hybrid.yaml --test-fold 1

# the full grid
python scripts/run_experiments.py --suite us8k  --models cnn hybrid
python scripts/run_experiments.py --suite sonyc --models cnn hybrid hybrid_small hybrid_tiny --seeds 1 2 3

# cost profile
python -m src.profile_model --clip-seconds 10 --runs 100

# evaluation + figures, then the LaTeX tables
python -m src.evaluate --checkpoint results/<run>/best.pt --plots
python scripts/make_report_tables.py
```

`make_report_tables.py` writes `report/tables/*.tex` and
`report/figures/accuracy_vs_cost.pdf` straight from the run JSONs — the report
never contains a hand-typed result.

## Building the report

```bash
python scripts/check_tex.py     # environments, braces, citations, recency floors
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Or upload `report/` to Overleaf. `plainnat` is used, so no extra `.bst` file is
needed.

---

## Real dataset statistics (measured from the official annotations)

SONYC-UST v2.3, coarse taxonomy, computed by `scripts/dataset_stats.py`:

| | Train | Validate | Test |
|---|---:|---:|---:|
| Clips | 13,538 | 538 | 664 |
| Mean tags per clip | 0.86 | 1.52 | 1.94 |
| Clips with no tag | 3,876 | 12 | 38 |
| Clips with 1 tag | 7,880 | 299 | 199 |
| Clips with >= 2 tags | 1,782 | 227 | 427 |
| Class imbalance ratio | 17.2x | 47.5x | 38.5x |

Two consequences for the study design, both discovered from the real data:

1. **The evaluation splits are genuinely polyphonic** — 42% of validate and
   **64%** of test clips carry two or more simultaneous tags. This is the regime
   in which the hybrid's long-range modelling is supposed to help, and it is
   absent from UrbanSound8K entirely.
2. **Rare classes are too rare to tune on.** `dog` has **6** positives in
   validate and `powered-saw` has **11** in test. Per-class threshold tuning and
   per-class AP for those classes will be extremely noisy; they must be reported
   with their support counts, and macro-averages must not be quoted without
   them.

Train labels come from ~3.06 annotators per clip. Aggregating by mean (soft
targets, what we use) versus max changes the positive count per class by roughly
2x, so the aggregation rule is a reportable design decision, not a detail.

## Verified so far

Everything below was actually run on this machine, not estimated:

- `scripts/smoke_test.py` — **9/9 checks** (front-end shapes, all seven model
  configurations, backward pass with mixup, attention pooling normalisation,
  metrics, validation-to-test threshold discipline, fp32 front-end under AMP,
  cost profiling). The AMP guard was mutation-tested: removing the fix makes it
  fail, so it is not vacuous.
- GPU path verified on an RTX 3050 6 GB with `torch 2.14.0+cu130`: ~0.7 min per
  UrbanSound8K epoch at batch 64 with AMP, ~3.0 GB peak VRAM.
- SONYC-UST annotation parsing validated against the real `annotations.csv`:
  all 8 coarse and 29 fine `*_presence` columns detected, none unmatched.
- End-to-end training on synthetic audio produced checkpoints, a metrics record
  and a cost profile without intervention.
- Parameter and MAC budgets for all six configurations, with the MAC counter
  cross-checked against a hand calculation of the convolutional stack:

  | Config | Params (M) | GMACs / 10 s clip |
  |---|---:|---:|
  | `cnn_small` | 0.29 | 4.10 |
  | `cnn` | 4.69 | 22.38 |
  | `hybrid_tiny` | 0.37 | 3.55 |
  | `hybrid_small` | 0.72 | 4.15 |
  | `hybrid` | 3.39 | 16.58 |
  | `hybrid_large` | 8.45 | 17.15 |
| `hybrid_noattn` (ablation) | 1.28 | — |

- `scripts/check_tex.py` — 36 references, all cited, 21/21 non-exempt entries
  from 2021 or later (100%, floor is 70%), 36/25 minimum count.

## Not yet done

- **No accuracy results yet.** Downloads are in progress; no model has been
  trained on real audio, so no quality number exists.
- **No trustworthy latency.** The development laptop's clock collapses ~8x under
  sustained single-thread load (stable ~88 ms for ~20 iterations, then ~760 ms).
  The profiler detects this and marks such runs untrustworthy; latency must be
  re-measured on a fixed-clock target. See `report/VERIFY.md`.
- **Citations need DOI confirmation** before the presentation — see
  `report/VERIFY.md`, section 1. This is blocking.
- **The LaTeX report has compile errors** and is parked until the project is
  built. It will be rewritten from measured findings rather than patched.
