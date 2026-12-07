# Tier-1 experiment queue for the 15 Nov deadline.
#
# Ordered so the most informative result lands first: the depth-matched
# control settles the paper's central mechanistic question, then the fold
# sweep brings UrbanSound8K to the full 10-fold protocol (n=10 makes the
# Wilcoxon test meaningful), then seed repeats remove the "single run,
# indicative" caveat from the polyphonic results.
#
# run_queue.py skips any job that already has a metrics.json, holds a PID
# lock so two queues cannot collide, and suppresses sleep while running.
# Safe to interrupt and re-run.

$ErrorActionPreference = "Continue"
$py = "C:\Users\thema\AppData\Local\Python\pythoncore-3.14-64\python.exe"
Set-Location "C:\Users\thema\Downloads\G2"

function Stage($name, $argline) {
    Write-Output ("=" * 70)
    Write-Output ("STAGE: {0}   [{1}]" -f $name, (Get-Date -Format "yyyy-MM-dd HH:mm"))
    Write-Output ("=" * 70)
    & $py scripts/run_queue.py @($argline -split ' ')
}

# --- 1. Depth-matched control: reviewer must-fix #1 -----------------------
Stage "depth-matched control, polyphonic" `
  "--config configs/poly_gpu.yaml --models hybrid_ffn --epochs 30 --out results_poly"

# --- 2. Missing third polyphonic arm --------------------------------------
Stage "polyphonic ablation (missing arm)" `
  "--config configs/poly_gpu.yaml --models hybrid_noattn --epochs 30 --out results_poly"

# --- 3. Folds 6-10: completes the official 10-fold protocol ---------------
Stage "US8K folds 6-10, hybrid" `
  "--config configs/us8k_gpu.yaml --models hybrid --folds 6 7 8 9 10 --epochs 30 --lr 0.0003 --out results_5fold"
Stage "US8K folds 6-10, cnn" `
  "--config configs/us8k_gpu.yaml --models cnn --folds 6 7 8 9 10 --epochs 30 --lr 0.0003 --out results_5fold"
Stage "US8K folds 6-10, ablated" `
  "--config configs/us8k_gpu.yaml --models hybrid_noattn --folds 6 7 8 9 10 --epochs 30 --lr 0.001 --out results_5fold"

# --- 4. Depth-matched control on UrbanSound8K, all 10 folds ---------------
Stage "US8K folds 1-10, depth-matched control" `
  "--config configs/us8k_gpu.yaml --models hybrid_ffn --folds 1 2 3 4 5 6 7 8 9 10 --epochs 30 --lr 0.0003 --out results_5fold"

# --- 5. Seed repeats on the polyphonic benchmark --------------------------
# Separates seed variance from fold variance, which the reviewer asked for
# explicitly and which no surveyed paper reports.
Stage "polyphonic seeds 1 and 2, all arms" `
  "--config configs/poly_gpu.yaml --models hybrid cnn hybrid_noattn hybrid_ffn --seeds 1 2 --epochs 30 --out results_poly"

Write-Output ("=" * 70)
Write-Output ("TIER1_ALL_DONE  [{0}]" -f (Get-Date -Format "yyyy-MM-dd HH:mm"))
Write-Output ("=" * 70)
