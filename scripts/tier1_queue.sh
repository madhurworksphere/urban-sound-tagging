#!/usr/bin/env bash
# Tier-1 experiment queue for the 15 Nov deadline.
#
# Launched with nohup from the Bash tool. A previous attempt used PowerShell
# Start-Process, whose host died ~20 min in and took the training child with
# it; nohup'd bash has already proven it survives multi-hour runs here.
#
# Ordered so the most informative result lands first. run_queue.py skips any
# job that already has a metrics.json, holds a PID lock, and suppresses sleep,
# so this is safe to interrupt and re-run.

cd /c/Users/thema/Downloads/G2 || exit 1
PY="/c/Users/thema/AppData/Local/Python/pythoncore-3.14-64/python.exe"

stage () {
  echo "======================================================================"
  echo "STAGE: $1   [$(date '+%Y-%m-%d %H:%M')]"
  echo "======================================================================"
  shift
  "$PY" scripts/run_queue.py "$@"
}

# 1. Depth-matched control -- reviewer must-fix #1
stage "depth-matched control, polyphonic" \
  --config configs/poly_gpu.yaml --models hybrid_ffn --epochs 30 --out results_poly

# 2. Missing third polyphonic arm
stage "polyphonic ablation (missing arm)" \
  --config configs/poly_gpu.yaml --models hybrid_noattn --epochs 30 --out results_poly

# 3. Folds 6-10 -- completes the official 10-fold protocol
stage "US8K folds 6-10, hybrid" \
  --config configs/us8k_gpu.yaml --models hybrid --folds 6 7 8 9 10 \
  --epochs 30 --lr 0.0003 --out results_5fold
stage "US8K folds 6-10, cnn" \
  --config configs/us8k_gpu.yaml --models cnn --folds 6 7 8 9 10 \
  --epochs 30 --lr 0.0003 --out results_5fold
stage "US8K folds 6-10, ablated" \
  --config configs/us8k_gpu.yaml --models hybrid_noattn --folds 6 7 8 9 10 \
  --epochs 30 --lr 0.001 --out results_5fold

# 4. Depth-matched control across all ten UrbanSound8K folds
stage "US8K folds 1-10, depth-matched control" \
  --config configs/us8k_gpu.yaml --models hybrid_ffn --folds 1 2 3 4 5 6 7 8 9 10 \
  --epochs 30 --lr 0.0003 --out results_5fold

# 5. Seed repeats on the polyphonic benchmark -- separates seed variance from
#    fold variance, which the reviewer asked for explicitly.
stage "polyphonic seeds 1 and 2, all arms" \
  --config configs/poly_gpu.yaml --models hybrid cnn hybrid_noattn hybrid_ffn \
  --seeds 1 2 --epochs 30 --out results_poly

# 6. Tier 3 -- learning-rate sensitivity sweep
echo "======================================================================"
echo "STAGE: learning-rate sweep   [$(date '+%Y-%m-%d %H:%M')]"
echo "======================================================================"
"$PY" scripts/lr_sweep.py --fold 1 --epochs 20

echo "======================================================================"
echo "TIER_ALL_DONE  [$(date '+%Y-%m-%d %H:%M')]"
echo "======================================================================"
