# Resume notes — paused 2026-09-06

## To restart training (picks up exactly where it stopped)

`run_queue.py --skip-existing` is on by default, so completed runs are skipped
and only unfinished ones re-run. Just re-issue:

```bash
python scripts/run_queue.py --config configs/poly_gpu.yaml --models hybrid cnn hybrid_noattn --epochs 30 --out results_poly
python scripts/run_queue.py --config configs/us8k_gpu.yaml --models hybrid        --folds 6 7 8 9 10 --epochs 30 --lr 0.0003 --out results_5fold
python scripts/run_queue.py --config configs/us8k_gpu.yaml --models cnn           --folds 6 7 8 9 10 --epochs 30 --lr 0.0003 --out results_5fold
python scripts/run_queue.py --config configs/us8k_gpu.yaml --models hybrid_noattn --folds 6 7 8 9 10 --epochs 30 --lr 0.001  --out results_5fold
```

Approx 16 h total on the RTX 3050. Sleep suppression is automatic inside
run_queue.py.

## State at pause

DONE and safe on disk:
- UrbanSound8K downloaded and extracted (8732 clips).
- `results_5fold/` — 15 completed runs, folds 1-5 x {cnn, hybrid, hybrid_noattn}.
  Headline: no architecture pair differs significantly; fold spread 15.3 pts vs
  ~1.3 pts between models; ~44 folds needed for power. See significance.json.
- `results_poly/` — US8K-Poly hybrid run was INTERRUPTED mid-training; its
  directory holds a partial log and possibly a best.pt but no metrics.json, so
  the queue will simply redo it. Nothing to clean up.
- `data/us8k-poly/` — 8683-clip polyphonic benchmark, fully generated. Does not
  need rebuilding.
- `report/review1.pdf` — compiles clean, 16 pages, 36 refs, 0 undefined.
- Demo verified (web + CLI).

NOT DONE:
- US8K folds 6-10 (15 runs) — completes the official 10-fold protocol.
- US8K-Poly training, all 3 arms.
- `report/review2.tex` — not yet written.
- Latency on fixed-clock hardware (this laptop throttles ~8x; profiler flags it).

ABANDONED:
- SONYC-UST audio. Zenodo throttled to 0.04 MB/s (131 h remaining) and only ~30%
  of each split was retrievable — 196 of 664 test clips, far too thin given the
  rare-class problem. Replaced by US8K-Poly, which is better suited to the actual
  research question (controlled polyphony, exact ground truth, balanced classes).
  6000 SONYC clips + annotations.csv remain in data/sonyc-ust/ if ever resumed;
  `data/_archives/.completed/` records which shards are done.

## Environment notes
- torch 2.14.0+cu130, CUDA works on the RTX 3050 6 GB.
- MiKTeX installed; pdflatex at
  C:\Users\thema\AppData\Local\Programs\MiKTeX\miktex\bin\x64
- Keep num_workers at 2. The commit limit is tight; 6 workers killed a run.
