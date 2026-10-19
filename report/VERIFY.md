# Pre-submission verification checklist

## 1. Citations - VERIFIED 2026-09-07 (no longer blocking)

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

## 2. Latency measurements (BLOCKING for Review 2, already handled in Review 1)

The development laptop is **not** a valid latency platform. Measured directly:
inference time is stable at ~88 ms for roughly 20 iterations, then jumps to
~760 ms and stays there — an ~8x clock collapse under sustained single-thread
load. A mean over a 30-run sweep therefore mixes two clock states, and the
ordering between models becomes an artefact of when each was profiled.

`src/profile_model.py` now compares the first and second half of every timing run
and sets `latency_trustworthy: false` when the ratio leaves `[0.8, 1.25]`.

For Review 2, measure on a fixed-clock target:

```bash
# on the target device (Raspberry Pi 4 or any Linux host)
sudo cpufreq-set -g performance          # pin the governor
python -m src.profile_model --presets cnn_small cnn hybrid_tiny hybrid_small hybrid hybrid_large \
    --clip-seconds 10 --runs 100 --out results/cost_profile_target.json
```

Confirm `latency_trustworthy` is `true` for every row before using the numbers.
Report median and interquartile range, state the device and governor, and note
that timing starts at raw PCM so the log-mel front-end is included.

Parameter and MAC counts are hardware-independent and were verified against a
hand calculation of the convolutional stack — those are safe to present now, and
are what Table 4 of the report commits to.

## 3. Report

- [ ] Compile: `pdflatex main` → `bibtex main` → `pdflatex main` → `pdflatex main`
      (or upload `report/` to Overleaf). `plainnat` is used so no extra `.bst` is
      needed; switch to `IEEEtran` if the venue requires it.
- [ ] Check the landscape comparison table fits and repeats its header correctly.
- [ ] Replace the placeholder team-member ordering in Table 6 (work plan) with the
      split you actually agreed.
- [ ] Confirm the SDG target numbers quoted (11.6 and 3.9) against the current UN
      indicator framework wording.

## 4. Data

- [ ] UrbanSound8K downloaded (request form) and extracted to `data/UrbanSound8K`
      with `metadata/UrbanSound8K.csv` present.
- [ ] SONYC-UST v2.3 downloaded from Zenodo record 3966543 to `data/sonyc-ust`
      with `annotations.csv` present.
- [ ] Confirm the coarse-class positive counts printed by
      `SonycUST.positives_per_class()` match the dataset paper before trusting
      any class-imbalance claim in the report.
