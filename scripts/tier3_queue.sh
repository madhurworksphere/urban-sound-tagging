#!/usr/bin/env bash
# Tier 3 -- the two catalogue items the study had not yet covered:
#   * ESC-50, the third dataset named in the project catalogue
#   * AST transfer learning, the catalogue's model arm #3
# Waits for the SONYC stage to release the GPU first.
cd /c/Users/thema/Downloads/G2 || exit 1
PY="/c/Users/thema/AppData/Local/Python/pythoncore-3.14-64/python.exe"

echo "[$(date '+%F %H:%M')] waiting for the SONYC stage to release the GPU"
while ! grep -qE "SONYC_ALL_DONE|SONYC_ABORTED" tier2_sonyc.log 2>/dev/null; do sleep 300; done
echo "[$(date '+%F %H:%M')] SONYC stage finished"

while [ ! -f data/ESC-50/meta/esc50.csv ]; do
  echo "[$(date '+%F %H:%M')] waiting for the ESC-50 download"; sleep 300
done

# --- ESC-50: 50 classes, only 40 clips each ---------------------------------
# The sharper test of the paper's thesis: if fold variance swamps the
# architectural effect on UrbanSound8K's 10 classes, it should swamp it
# harder here, where every fold estimate rests on 8 test clips per class.
for MODEL in hybrid cnn hybrid_ffn hybrid_noattn; do
  echo "======================================================================"
  echo "STAGE: ESC-50 $MODEL   [$(date '+%F %H:%M')]"
  echo "======================================================================"
  "$PY" scripts/run_queue.py --config configs/esc50_hybrid.yaml \
      --models "$MODEL" --folds 1 2 3 4 5 --epochs 30 --lr 0.0003 --out results_esc50
done

# --- AST transfer arm -------------------------------------------------------
echo "======================================================================"
echo "STAGE: AST transfer, UrbanSound8K folds 1-5   [$(date '+%F %H:%M')]"
echo "======================================================================"
"$PY" scripts/run_queue.py --config configs/ast_us8k.yaml \
    --models ast --folds 1 2 3 4 5 --epochs 15 --lr 0.00001 --out results_ast

echo "======================================================================"
echo "TIER3_ALL_DONE  [$(date '+%F %H:%M')]"
echo "======================================================================"
