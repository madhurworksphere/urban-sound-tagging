# Pre-submission verification checklist

Status: the study is complete. The deliverable of record is `manuscript.pdf`.
Nothing on this list is blocking.

## 1. Citations — VERIFIED 2026-09-07

All 36 entries were checked against the Crossref API by
`scripts/verify_dois.py`. Result:

- **29 entries carry a DOI, and every one resolves to the correct paper**
  (title similarity 1.00, year matching). Verify yourself with:
  `python scripts/verify_dois.py --resolve`
- Two entries flag as low similarity but are correct: Crossref stores truncated
  titles for them (`piczak2015esc` -> "ESC", `bello2019sonyc` -> "SONYC").
  Both resolve to the right paper, author and year.
- **7 entries legitimately have no DOI** because their venues register none:
  NeurIPS (`vaswani2017attention`, `baevski2020wav2vec2`, `huang2022audiomae`),
  ICLR (`zhang2018mixup`), PMLR (`chen2023beats`, `turian2022hear`), and the
  DCASE 2020 workshop (`cartwright2020sonycustv2`). These are correctly cited
  by venue, volume and pages; a missing DOI is not an error for them.
- `cartwright2019sonycust` had no DOI; the DCASE DOI `10.33682/j5zw-2t88` was
  located and verified, and has been added.

Two DOI proposals from the fuzzy title search were **rejected as wrong papers**:
a 2025 Springer chapter offered for `vaswani2017attention`, and a
proceedings.com identifier offered for `huang2022audiomae`. Fuzzy search is
unreliable for venues without DOIs; the `--resolve` direction is the trustworthy
one.

Machine-readable results: `report/doi_check.json`.

After any change to `references.bib`, re-run:

```bash
python scripts/verify_dois.py --resolve
python scripts/check_tex.py
```

`check_tex.py` enforces the guideline floors: at least 25 entries, at least 70%
of non-exempt entries from the last five years, no cited-but-missing keys, and
no uncited entry (an uncited entry never reaches the printed reference list).

## 2. Latency — RESOLVED by not claiming it

The development laptop is **not** a valid latency platform. Measured directly:
inference time is stable at ~88 ms for roughly 20 iterations, then jumps to
~760 ms and stays there — an ~8x clock collapse under sustained single-thread
load. A mean over a 30-run sweep therefore mixes two clock states, and the
ordering between models becomes an artefact of when each was profiled. Repeated
profiling of the same models returned session means differing by up to 11.8x
(the hybrid on a 4 s clip, one thread: 1430 ms in one session, 121 ms in another),
within-session standard deviations reaching 58% of the mean even in runs that
pass the drift check, and one run of
4002 ± 5481 ms at a drift ratio of 0.4.

`src/profile_model.py` compares the first and second half of every timing run and
sets `latency_trustworthy: false` when the ratio leaves `[0.8, 1.25]`.

**How this was resolved.** No fixed-clock target was obtained, so the cost axis
in the manuscript is **parameters and MACs**, which are deterministic and
hardware-independent and were verified against a hand calculation of the
convolutional stack. The manuscript reports no latency: the latency column was
removed from the configurations table in response to the December reviewer
report, and "Cost-Aware" was dropped from the title. **No real-time factor is
claimed anywhere in the study**, and the "RTF 5.13" figure that appeared in
working notes is withdrawn. The limitation is stated in the manuscript's
Discussion and listed as future work.

Should a fixed-clock host become available:

```bash
# on the target device (any Linux host with a pinnable governor)
sudo cpufreq-set -g performance
python -m src.profile_model --presets cnn hybrid hybrid_ffn hybrid_noattn \
    --clip-seconds 4 --runs 100 --out results/cost_profile_target.json
```

Confirm `latency_trustworthy` is `true` for every row before using the numbers.
Report median and interquartile range, state the device and governor, and note
that timing starts at raw PCM so the log-mel front-end is included.

## 3. Reports — all compile clean

| Document | Pages | Errors | Undefined refs |
|---|---:|---:|---:|
| `manuscript.pdf` — the paper | 23 | 0 | 0 |
| `review1.pdf` — Review-1 report + addendum | 20 | 0 | 0 |
| `review1_landscape.pdf` | 37 | 0 | 0 |
| `datasets.pdf` | 6 | 0 | 0 |
| `review1_slides.pdf` | 29 | 0 | 0 |
| `da1_slides.pdf` | 25 | 0 | 0 |

```bash
python scripts/check_tex.py
cd report && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

`plainnat` is used so no extra `.bst` is needed; switch to `IEEEtran` if the
venue requires it. One pre-existing 1.48 pt overfull hbox remains in
`manuscript.tex`.

- [x] Landscape comparison table fits and repeats its header.
- [x] Work-plan tables name a single author throughout — Madhur Yadav — with no
      placeholder ordering left.
- [ ] Confirm the SDG target numbers quoted (11.6 and 3.9) against the current UN
      indicator framework wording.

`main.tex` is a superseded first draft of the Review-1 report and carries a
banner saying so. It is not part of the deliverables.

## 4. Data — all four acquired

- [x] UrbanSound8K extracted to `data/UrbanSound8K` with
      `metadata/UrbanSound8K.csv` present. 8732 clips, 10 official folds.
- [x] ESC-50 extracted to `data/ESC-50` with `meta/esc50.csv` present.
      2000 clips, 50 classes, 5 official folds of 400.
- [x] SONYC-UST v2.3 downloaded from Zenodo record 3966543 to `data/sonyc-ust`,
      annotations **and** all 19 audio shards. 13,538 / 538 / 664.
- [x] US8K-Poly generated to `data/us8k-poly`. 8697 soundscapes, sources
      partitioned by UrbanSound8K fold before mixing.
- [x] Coarse-class positive counts printed by `SonycUST.positives_per_class()`
      match the figures quoted in `datasets.tex`, which were computed from the
      distributed `annotations.csv` rather than taken from the dataset paper.

## 5. Claims that must not drift

Three things are easy to get wrong when quoting this work:

1. **The Wilcoxon floor.** The exact two-sided test cannot return significance
   at n ≤ 5; its smallest attainable p is 2/2ⁿ, so 0.0625 at n=5. Every ESC-50
   and AST comparison sits at that floor by construction. Quote the paired
   *t*-test there (uncorrected and fold-corrected), and never present 0.0625
   as evidence of a real null.
2. **AST is folds 1–5 only.** Folds 1–5 are harder than 6–10. Comparing the
   n=5 probe against the in-house arms' 10-fold means inflates its margin by
   roughly a point.
3. **Attention is +3.54, not +12.07.** The 12.07-point gap over the naive
   ablation includes +8.53 from encoder depth. Quoting the ablation gap as the
   attention effect overstates it by about 3.4×. With the ablated arm at its
   own rate (1e-3, 0.7326) depth is +7.97 and the factor 3.3×; attention is
   unchanged.
4. **ESC-50 is not significant after correction.** Three seeds per fold,
   every arm at the rate selected on UrbanSound8K (ablated arm 1e-3):
   uncorrected paired *t* on per-fold seed means gives p = 0.003–0.025; the
   Nadeau–Bengio corrected test with Holm gives 0.064–0.160. Quote a
   consistent ordering at 30 epochs (hybrid first on every fold, 14 of 15
   runs), never "significant". The p = 0.014 against the ablated arm exists
   only at the shared 3e-4, which cost that arm 6.2 points: quote it as a
   tuning artefact. With every arm at a rate selected on ESC-50
   (`scripts/esc50_tuning.py`) the hybrid still leads at 30 epochs, first on
   4 of 5 folds and 7 of 15 runs (Holm 0.32–0.59), and is fourth of five at
   60, first on no fold.
   The AST probe's advantage over the 30-epoch arms survives Holm only against
   the ablated arm (0.021), and over the 60-epoch arms against none
   (0.09–0.20); only the fine-tuned AST's survives against every arm at both
   budgets.
5. **Do not quote post-hoc n₈₀.** It was replaced by a sensitivity analysis
   (MDE at 80% power, and the d_z floor that repetition cannot cross: 0.99 on
   UrbanSound8K, 1.62 on ESC-50).
6. **The learning rate was tuned per architecture on UrbanSound8K and ESC-50
   only.** On US8K-Poly and SONYC-UST every arm but the ablated one ran at
   3e-4. The UrbanSound8K selection is a 50-epoch pilot and the ESC-50 one a
   30-epoch grid, whose 1e-3 is not the best rate at 60 epochs for either
   depth-matched control. The 8.3-point LR effect is the 50-epoch pilot; the
   7.1/7.3-point spreads are a 20-epoch sweep; the main runs are 30 epochs.
7. **UrbanSound8K at 60 epochs does not establish the budget effect.** Over
   all ten folds (seed 42, four arms) the baseline leads, 0.797 against the
   hybrid's 0.784, but no pair is significant, and the change in the
   hybrid-minus-baseline difference from 30 epochs (−2.26 points) is
   significant only uncorrected (p = 0.009; corrected 0.056). Quote
   UrbanSound8K as consistent with the budget effect, not as evidence for it.
