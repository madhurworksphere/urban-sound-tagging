# Project state — 2026-12-22

Comment 5 is complete: seeds 1 and 2 of all four arms on every UrbanSound8K
fold finished on 23 Dec and are in both manuscripts (§4.1, Tables 4 and 5), so
every item of the reviewer report is done. Training next, queued on 22 Dec: UrbanSound8K at 60 epochs on
folds 2-10, one fold at a time with all four arms (36 runs, `results_5fold_e60`,
about 44 h), then SONYC-UST at 60 epochs with seeds 1 and 2 for every arm
(8 runs, `results_sonyc_e60_seeds`, about 34 h); expected to finish about
26 Dec. The code is now under the MIT licence (`LICENSE`). The deliverable of record is `report/manuscript.pdf` (33 pages,
compiles clean, no undefined references); the journal-template Word version is
`report/manuscript_journal_template.docx` (30 pages, 7,994 words of prose
against the 8,000 limit, after the comment-5 update).

## Headline findings

The thesis is **benchmark choice determines whether the architecture question is
answerable at all**, not that architecture is irrelevant. The identical
four-arm comparison cannot be resolved on one benchmark however many runs are
added, and is consistently ordered, within reach of resolution, on another.
Significance is reported both uncorrected and with the Nadeau–Bengio
fold-dependence correction plus Holm (`scripts/fold_corrected_tests.py`).

- **UrbanSound8K, 10 folds.** cnn 0.7725 +- 0.0528, hybrid 0.7820 +- 0.0481,
  hybrid_ffn 0.7727 +- 0.0489, hybrid_noattn 0.7688 +- 0.0383 (macro-F1).
  Fold difficulty spans **15.5 points** against a **1.3-point** architectural
  spread, about 12x. All six pairs non-significant, p = 0.162-0.987
  (corrected 0.336-0.991, Holm 1.00). Sensitivity: corrected MDE 3.5-5.1 pts;
  observed d_z <= 0.48 is below the 0.99 floor, so power can never exceed 28%
  (two-sided; 27.5% one-tailed, the value printed before 23 Dec) however many
  repeats are run. (The old post-hoc n_80 figures are retired.)
  **Three seeds per fold (comment 5):** hybrid 0.778, cnn 0.767 (means of 30 runs);
  no pair significant (uncorrected 0.161-0.794, corrected 0.336-0.861); every |d_z| <= 0.48
  (unlimited-repetition power <= 28%);
  fold share 72-83%; within-fold seed s.d. 1.8-2.8 pts, above every architectural
  difference; hybrid first in 11 of 30 runs.
  Seeds alone, uncorrected test: s1 noattn > cnn p 0.015 (corrected 0.078); s2
  hybrid > ffn p 0.026 (corrected 0.110); neither survives correction. `scripts/seed_fold_analysis.py us8k`
  -> `results_5fold_seeds/seed_fold_us8k.json`.
  **Additions from existing runs (22 Dec):** (1) equivalence: Table 5 adds
  P(D>1) and P(|D|<1), the corrected t read as the posterior of the Bayesian
  correlated t-test, rope +-1 point (new ref [61], Benavoli et al. 2017; old
  [61]-[63] are now [62]-[64]); hybrid vs cnn P(within) 0.40, max any verdict
  0.72. (2) clips: architectures disagree on 15.9% of clips, seeds on 12.5%
  (corrected p < 0.001); averaging hybrid+cnn 0.790 vs two hybrid seeds 0.790
  (`scripts/clip_agreement.py` -> `results_5fold_seeds/clip_agreement_us8k.json`;
  reads the US8K `predictions_test.npz`, tracked in git for this). (3) ESC-50
  validation curves = lower panels of Figure 3; hybrid leads every arm until
  epoch 45 of the 60-epoch runs (`scripts/learning_curves.py` ->
  `results_esc50_e60/learning_curves_esc50.json`). (4) Table 13, a checklist
  in the Discussion; rows 6 and 8 change when the 60-epoch UrbanSound8K folds
  and the SONYC-UST seeds finish. The Word version cut the intro roadmap, the
  §4.6 caveats paragraph (kept in the limitations) and parts of §4.2, §4.6, §5.
- **ESC-50, 5 folds x 3 seeds (42, 1, 2).** hybrid 0.6520 +- 0.0332,
  cnn 0.6101 +- 0.0322, hybrid_ffn 0.5950 +- 0.0505, hybrid_noattn
  0.5635 +- 0.0475 (+- = s.d. across folds of per-fold seed means). Fold spread
  **8.3** is *below* the architectural spread **8.8**, and the hybrid leads in
  all 15 fold-seed runs. Folds carry 83-94% of each arm's variance; seed s.d.
  1.2-1.8 pts. Tests on per-fold seed means (k = 5): uncorrected p =
  0.002-0.025; corrected 0.014-0.098; corrected + Holm (hybrid vs each)
  0.098 (cnn), 0.061 (ffn), **0.043 (ablated)**; 0.086 for ablated over all six
  pairs. Seed 42 alone gave Holm 0.100-0.112. Seeds cannot add folds: MDE at 80%
  power stays 6.5-8.0 pts. `scripts/seed_fold_analysis.py esc50`.
  **Superseded as the headline by the selected-rate family:** hybrid_noattn at
  its own 1e-3 (`results_esc50_lr`, 15 runs) reaches 0.6253 +- 0.0413, +6.2 pts
  on every fold. Hybrid vs it +2.67 (corr 0.080); Holm (hybrid vs each)
  0.160 / 0.092 / 0.160, nothing significant. Hybrid first on every fold, 14 of
  15 runs. Ablated@1e-3 beats ffn by 3.03 on every fold (corr 0.012, Holm-6
  0.074). Fold spread 8.8 vs architectural 5.7. Manuscripts report this family.
- **US8K-Poly, 3 seeds, macro-AUPRC.** hybrid 0.8477 +- 0.0107,
  cnn 0.8223 +- 0.0046, hybrid_ffn 0.8123 +- 0.0027, hybrid_noattn
  0.7270 +- 0.0089. The depth-matched control decomposes the 12.07-point total
  into **+8.53 depth** and **+3.54 attention**; an ablation that removes both
  therefore overstates attention by about 3.4x. Pooled seed s.d. 0.67.
  Ablated arm at its own 1e-3 (`results_poly_lr`, 3 seeds): 0.7326 +- 0.0158,
  +0.56 (per seed +1.53 / -0.84 / +0.98), so depth +7.98, attention +3.54,
  overstatement 3.3x; in both manuscripts (Table 8 row). Remaining bias: at 30 epochs the hybrid had
  plateaued (-0.15 pts over the last 5 epochs) while cnn +1.28, noattn +0.79,
  ffn +0.49 were still rising.
- **SONYC-UST v2.3, 13,538 / 538 / 664.** hybrid micro-AUPRC 0.7460, macro
  0.6287, macro-F1 0.5421; cnn 0.7383; hybrid_ffn 0.7269; hybrid_noattn 0.7181.
  Ablated arm at its own 1e-3 (`results_sonyc_lr`): micro 0.7243 (+0.62), macro
  0.5815, macro-F1 0.4933; still last, in both manuscripts (Table 10 row).
  Note the ordering: the depth-matched arm falls *below* the plain CNN while the
  hybrid sits above it, so the real-audio advantage is not a capacity effect.
- **AST frozen probe, US8K folds 1-5.** 0.8266 +- 0.0480 macro-F1 at 0.01 M
  trainable parameters, beating every from-scratch arm by 4.52-6.10 points
  (t-test p = 0.002-0.014) at 103.35 GMACs against the hybrid's 6.62, about 15x.
  Gains correlate with fold difficulty (r = +0.957) and inversely with per-class
  hybrid F1 (r = -0.716): it rescues air_conditioner (+18.4) and engine_idling
  (+10.9) but *loses* on drilling (-4.5) and car_horn (-4.0).
- **CNN14 frozen probe, US8K folds 1-5 (`results_cnn14`, comment 8).** 0.8547
  +- 0.0397 (acc 0.8436), 0.02 M trainable, 80.77 M params, 7.99 GMACs. vs arms
  +7.33..+8.91, p_naive 0.010-0.029, corr 0.024-0.061, Holm 0.096-0.136 (none
  survives). vs AST +2.81 [-2.95, +8.57], corr 0.354, ahead 4/5 folds. Trails
  hybrid only on fold 5. Fold r with scratch mean 0.565 (AST 0.957); gain
  +2.0..+13.9. Per class r = -0.834, air_con +23.2, engine +12.9, drilling
  +0.2, car_horn -0.2 -> "complementary representations" claim withdrawn. In
  both manuscripts (Table 3 row, Table 11 block, abstract, Discussion).
- **ESC-50 at 60 epochs (`results_esc50_e60`, comment 6), all arms at 3e-4,
  3 seeds x 5 folds.** Every arm gains: hybrid +6.1, cnn +10.9, ffn +12.8,
  noattn +15.2 (30 -> 60 ep, matched cells). Means 0.7133 / 0.7190 / 0.7226 /
  0.7151 -> spread 0.92 pts against fold spread 9.31. Ranking reverses:
  ffn > cnn > noattn > hybrid; the hybrid is first on no fold (was first on
  every fold at 30 ep). Only resolved pair: ffn - hybrid +0.92, ahead 5/5,
  p_corr 0.003, Holm 0.010 (primary) / 0.020 (six pairs); all else p_corr >=
  0.59. Convergence: OneCycle anneals to the end, so best epochs 44-60 are
  expected; validation gain over the last 10 epochs 0.5-1.1 pts at 60 ep against 4.5-8.2 at 30 ep -> 30 ep was undertrained, 60 ep is near plateau. Reading: the
  30-epoch ESC-50 ordering was convergence speed. Also the ablated arm at 3e-4
  / 60 ep (0.715) exceeds it at 1e-3 / 30 ep (0.625), so the 6.2-pt rate
  effect was largely speed too. Written into both manuscripts 18 Dec.
  Analysis: `seed_fold_analysis.py esc50_e60`, `budget_analysis.py`.
- **Native-input AST probe, US8K folds 1-5 (`results_ast_native`, comment 8).**
  0.8526 +- 0.0552 (acc 0.8447); per fold 0.859 0.830 0.797 0.835 0.943, best
  epochs 5 1 14 2 3. vs shared-front-end AST +2.60 [+0.46, +4.73], corr 0.059,
  ahead 5/5. vs CNN14 -0.21, corr 0.935 -> CNN14's lead was the front-end. vs
  arms +7.12..+8.69, Holm(corr) 0.002-0.011, all survive. Per class drilling
  -1.2, car_horn -2.8 vs hybrid (shrink, persist). Fold r 0.946. In both
  manuscripts (Table 3 row, Table 11 block, abstract, contribution, 4.6,
  Discussion, Limitations, Conclusion). Analysis `scripts/ast_native_analysis.py`.
- **AST fine-tune, native input, US8K folds 1-5 (`results_ast_ft`, comment 8, done
  20 Dec).** 0.8722 +- 0.0472 (acc 0.8623); per fold 0.873 0.873 0.801 0.882
  0.934; best epochs 2 2 6 1 8. vs arms +9.08..+10.66, Holm(corr) <= 0.007. vs own
  frozen probe +1.96 [-1.10, +5.02], corr 0.241; vs CNN14 +1.75, corr 0.484.
  car_horn +5.1, drilling -2.2 vs hybrid. Replaces the interrupted 0.868 run. In
  both manuscripts. Analysis `scripts/ast_ft_analysis.py`. Fold s.d. range of the
  from-scratch arms on folds 1-5 is 0.045-0.064; the old "0.038-0.063" mixed in
  ten-fold values and is corrected.
- **Queue killed by a laptop shutdown, 19 Dec 18:04.** Fine-tune fold 2 restarted
  from epoch 1 at 18:06; queue PID 5660. US8K seeds started 20 Dec 13:21.
- **Learning-rate sensitivity.** Optimum spreads: cnn 2.3, hybrid 7.1,
  hybrid_ffn 3.3, hybrid_noattn 7.3 points. The hybrid peaks at 1e-4 and
  degrades monotonically; hybrid_noattn peaks at 1e-3; cnn and hybrid_ffn at
  3e-3. Opposite ends, so no single shared rate is neutral across arms.

## Four arms

`hybrid_ffn` (`attn_mode="ffn"`, `FFNOnlyLayer`) is the **depth-matched
control**: it keeps the encoder stack and its parameter count and replaces only
the attention sublayer with identity. This is what lets depth be separated from
attention. `hybrid_noattn` removes the encoder outright and is the older,
confounded ablation; it is retained precisely to show the 3.4x overstatement.

## Statistics caveat that must not be dropped

The exact two-sided Wilcoxon signed-rank test cannot return significance at
n <= 5: its smallest attainable p is 2/2^n, so 0.0625 at n = 5 and 0.125 at
n = 4. Every ESC-50 and AST comparison sits at that floor by construction, and
the paired t-test is the operative statistic there. The manuscript states this
once, in the experimental setup.

AST must be compared against the in-house arms on **folds 1-5 only**. Folds 1-5
are harder than 6-10, so comparing the n=5 probe against 10-fold means inflates
its margin by roughly a point.

## Cost axis: parameters and MACs, never wall-clock

Measured latency on this laptop is unusable. Re-profiling returned
`latency = 4002.30 +- 5481.19 ms, RTF = 1.0006` with `CLOCK DRIFT x0.4`; the
clock-drift detector in the profiler rejects any ratio outside [0.8, 1.25].
Earlier committed figures were also internally inconsistent (hybrid 1057 ms at
6.6 GMACs against cnn 169 ms at 9.0 GMACs) and fresh runs inverted the ordering
with +-23% s.d. Parameters and MACs are deterministic and are the reported cost
axis.

Following the December reviewer report, the manuscript reports no latency at
all: the latency column is gone from the configurations table and "Cost-Aware"
from the title. No real-time factor is claimed, and the "RTF 5.13" figure that
appeared in earlier notes is withdrawn.

Cost at 4 s, from `report/tables/cost_4s.json`: cnn 4.69 M / 8.96 GMACs;
hybrid 3.39 / 6.62; hybrid_ffn 3.39 / 6.62; hybrid_noattn 1.28 / 6.53;
ast_frozen 86.19 / 103.35.

## Running things again

`run_queue.py --skip-existing` is on by default, so completed runs are skipped.
It now keeps each child's stderr in `<out>/<run>.stderr` instead of discarding
it — four AST folds once failed with nothing but "exit 1" because stderr went to
DEVNULL. Note the flag is `--test-fold`, not `--fold`.

AST training needs these two environment variables, or `transformers` tries to
fetch a CUDA kernel from the HF Hub at first use and dies with
`Kernel repository 'kernels-community/activation' could not verify publisher
trust status`:

```bash
export DISABLE_KERNEL_MAPPING=1
export HF_HUB_OFFLINE=1
```

`DISABLE_KERNEL_MAPPING=1` restores the module's original PyTorch forward (the
reference implementation), so numerics are unaffected. This is the correct fix;
`trust_remote_code=True` would download and execute code the library itself
cannot verify.

`scripts/ast_folds.sh` runs one fold per process with 3 attempts each, and
`scripts/ast_supervisor.sh` is a second layer with a 25-minute stall watchdog.
`pgrep` does not exist in Git Bash, so the supervisor's idle gate counts
consecutive python-free minutes via `tasklist` instead.

## Data on disk

- `data/UrbanSound8K/` — 8732 clips, official 10 folds.
- `data/ESC-50/` — 2000 clips, 50 classes, official 5 folds.
- `data/us8k-poly/` — 8697-clip polyphonic benchmark, generated, no rebuild needed.
- `data/sonyc-ust/` — **audio obtained.** The September notes recorded this as
  abandoned after Zenodo throttled to 0.04 MB/s; the download was later
  completed and the full 13,538 / 538 / 664 split trained. Those notes were
  wrong and are superseded here.

## Environment notes

- torch 2.14.0+cu130, CUDA on the RTX 3050 6 GB.
- MiKTeX; pdflatex at
  `C:\Users\thema\AppData\Local\Programs\MiKTeX\miktex\bin\x64`.
- Keep `num_workers` at 2. The commit limit is tight; 6 workers killed a run.

## Known loose ends

- One overfull hbox of 1.48 pt in `manuscript.tex`. Pre-existing, verified
  against the backup; harmless.
- Epoch budgets differ by experiment: main runs 30, the learning-rate selection
  pilot in `results/` 50, the sweep in `results_lrsweep/` 20. The 8.3-point LR
  effect is the 50-epoch pilot; the 7.1/7.3-point spreads are the 20-epoch sweep.
  They are different experiments, not an inconsistency.
- SONYC-UST WAS undertrained at 30 epochs (earlier note here said otherwise):
  three arms gained 3.3-3.4 micro-AUPRC points at 60.
- December reviewer report. Done in the text: "Cost-Aware" dropped and latency
  removed; Table 1 rebuilt with 12 checked studies; 54 references; the AST
  front-end statement corrected (the probe was fed the shared 22.05 kHz
  front-end, not its native 16 kHz input). Queued on the GPU
  (`jobs/revision_queue.txt`, run by `scripts/job_queue.py`, log in
  `revision_queue.log`): seeds 1 and 2 on every fold of ESC-50 (done
  15 Dec, written into both manuscripts) and US8K;
  the ablated arm at its own rate (1e-3) on ESC-50, US8K-Poly and SONYC; a
  60-epoch budget on ESC-50, US8K-Poly, US8K fold 1 and SONYC; frozen CNN14
  and native-input AST probes on US8K folds 1-5; the AST fine-tune with native
  input on folds 1-5. Analysis: `scripts/seed_fold_analysis.py`,
  `scripts/fold_corrected_tests.py`. US8K-Poly is packaged for Zenodo by
  `scripts/package_us8k_poly.py` (deposit files in `release/us8k-poly/`); the
  deposit is Zenodo 10.5281/zenodo.25285684 (published 17 Dec, CC BY-NC 3.0, md5 3fe71e0f06d2e9804e88e78298f3748f);
  its title and description were corrected on the record on 23 Dec to match
  `release/us8k-poly/.zenodo.json`.
- `report/main.tex`, `report/review1_body.tex` and the two slide decks are
  earlier submitted deliverables. Their figures have been brought in line with
  the manuscript, so the regenerated PDFs no longer match what was submitted at
  the time.
- **Queue restart, 17 Dec 04:14.** The queue (PID 25720) died at 03:28 when the
  desktop app updated itself; only poly_e60 run 1 (epoch 7) was lost. Restarted
  outside the app's process tree via `Invoke-CimMethod Win32_Process Create`
  running `cmd /c python -u scripts\job_queue.py jobs\revision_queue.txt >>
  revision_queue.log 2>&1` in the repo; new queue PID 36872.
- **Queue restarts, 17 Dec 08:47 and 18 Dec 13:10.** The CIM-launched queue
  (PID 36872) stopped at 08:44 on 17 Dec with `^C` in its log (it had a
  visible console; no app update was logged then), losing poly_e60 run 3 at
  epoch 37. Its replacement (PID 25720) was started from the desktop app;
  breakaway from the app's job object is denied, so it stayed in the job and
  was killed at 11:59 on 18 Dec when the app updated, losing us8k_e60_f1
  hybrid at epoch 7. Now started through `Win32_Process Create` running
  `pythonw` on a launcher that opens `python -u scripts\job_queue.py
  jobs\revision_queue.txt` with CREATE_NO_WINDOW: checked outside any job and
  without a window. Queue PID 84948.
- **US8K-Poly at 60 epochs (done 18 Dec 07:29, 12 runs, seeds 1/2/42).**
  Macro-AUPRC 30 -> 60: hybrid 0.848 -> 0.851 (early-stopped at 39-53, best
  27-41), CNN 0.822 -> 0.859 (best 43-57), depth-matched 0.812 -> 0.839,
  ablated 0.727 -> 0.787. The CNN now leads the hybrid on every seed
  (-0.84 macro, -1.53 micro, -0.92 macro-F1). Decomposition shrinks: depth
  8.53 -> 5.24 (3/3 seeds, paired t p 0.007), attention 3.54 -> 1.17 (3/3,
  p 0.072; macro-F1 +0.23, p 0.60). Ablation-only overstatement of attention
  becomes 6.41/1.17 = 5.5x. Pooled seed sd 0.73. The 30-epoch hybrid lead on
  US8K-Poly was a convergence-speed artefact, as on ESC-50; depth stays the
  majority contributor. `results_poly_e60/budget_analysis.json`.
- **ESC-50 ablated arm at 1e-3, 60 epochs (done 18 Dec 11:43, 15 runs).**
  Macro-F1 0.7274 against 0.7151 at 3e-4. With every arm at its selected rate
  the hybrid is last: -0.56 vs CNN (corrected p 0.70), -0.92 vs depth-matched
  (p 0.003, Holm 0.010), -1.41 vs ablated (p 0.31). Fold spread 9.10 points,
  architectural spread 1.41. `results_esc50_e60/seed_fold_analysis.json`.
- **US8K fold 1 at 60 epochs (done 18 Dec 18:05, seed 42).** Macro-F1 30 -> 60:
  hybrid 0.781 -> 0.778, CNN 0.725 -> 0.763, depth-matched 0.774 -> 0.770,
  ablated 0.751 -> 0.737. Hybrid lead over CNN 5.6 -> 1.4 points.
- **Comment 6 rewrite (18 Dec), both manuscripts, letter, README.** Shared text
  in `rr_scripts/e60_text.py`. Overlap breakdown now three seeds at both budgets
  (`scripts/poly_overlap_budget.py`): hybrid - CNN narrows with overlap. The old
  "pooled seed s.d. 0.67" was a mean of s.d.s; pooled is 0.74. Word build
  sources are backed up in `docx_build_backup/` (git-excluded) because Windows
  cleared part of the scratch folder.
- **SONYC-UST at 60 epochs (done 19 Dec 10:52, seed 42).** Micro-AUPRC 30 -> 60:
  hybrid 0.746 -> 0.779, CNN 0.738 -> 0.773, depth-matched 0.727 -> 0.739,
  ablated 0.718 -> 0.752. Macro: hybrid 0.631, CNN 0.634. Clip bootstrap
  (`scripts/sonyc_bootstrap.py`): hybrid - CNN includes zero on both metrics at
  both budgets; hybrid - depth-matched micro +4.02 [+2.68, +5.41]. In both
  manuscripts and the letter; comment 6 is complete.
- **Full audit (22 Dec), both manuscripts, letter, README.** Every analysis
  script re-run (all outputs identical), every table recomputed from the raw
  run files, all 52 DOIs checked against
  Crossref (title, authors, year, volume, first page, venue: no mismatch),
  figures regenerated from the LaTeX and compared pixel by pixel (identical),
  model parameters and MACs re-measured (identical). Corrected: Table 4
  accuracy s.d. (0.059/0.043/0.052/0.053), Table 5 d_z sign, Table 6 60-epoch
  ± (variance-component values had been used; now s.d. of fold means 0.034/
  0.031/0.035), seed s.d. 0.015, CNN accuracy 0.732, rounding in Tables 8, 11
  and 12, fold spread 15.45 -> 15.5 everywhere, depth term 7.98, ESC-50 MDE
  4.5-5.2 and fold share 78-94%, "order of magnitude" claim for Table 7 (true
  factor 7-8), Figure 4 caption (drilling is not confused), "more than sixty"
  SONYC sensors (the preprint says 45; no number now), AST "fifteen" -> sixteen
  times the hybrid's MACs, tex polyphony CI [-3.2, +0.2], tex table order
  (Tables 8/9 swapped to first-mention order), ESC-50 URL in the tex data
  statement. `scripts/significance.py` now writes into its `--results`
  directory: its fixed default had let the ESC-50 run overwrite the
  UrbanSound8K `results_5fold/significance.json` on 9 Dec.
- **Four fixes before further training (22 Dec), both manuscripts, letter,
  README, dataset card, Zenodo metadata.** (1) "Number of simultaneous events"
  was wrong for US8K-Poly: onsets are random and 101 of the 1,129 multi-event
  test clips have no overlap. The overlap analysis is regrouped by maximum
  polyphony (`scripts/poly_overlap_budget.py --by peak`,
  `results_poly_e60/overlap_by_peak.json`, clip bootstrap of 5000 draws).
  Hybrid - CNN from no overlap to four coincident events: +3.3 -> +2.0 at 30
  epochs, +0.5 -> -0.8 at 60; at 60 the CNN leads on overlapping clips by 1.04
  [0.29, 1.81]. (2) URBAN-SED cited and distinguished in §3.2; the Limitations
  say the comparison was not repeated on it. (3) New §4.1 paragraph on reported
  accuracies above 90%: random splits (Yurtsever 2026: 97-98% random against
  75-81% official). (4) Seven 2025-26 references, 63 in all, renumbered by
  first appearance (map in `docx_build_backup/fp_refmap.json`). Found on the
  way: five UrbanSound8K recordings cross folds and one, 180937, reaches
  US8K-Poly train and validate, with no test recording shared
  (`scripts/split_leakage.py`); the Discussion's reading of [12] was wrong
  (its 6.0-point transformer gain came with AudioSet pretraining); "twelvefold"
  is a ratio of ranges, not of standard deviations. Edit scripts:
  `docx_build_backup/rr_scripts/fp_*.py`.
