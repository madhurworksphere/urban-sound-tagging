#!/usr/bin/env bash
# AST linear probe, UrbanSound8K folds 1-5.
#
# Launched as a wrapper script rather than by nohup'ing python directly:
# the tier queues survived 40+ hours this way, while two direct launches of
# run_queue.py were terminated within minutes with no traceback and no exit
# line in the log. Same command, different parent.
cd /c/Users/thema/Downloads/G2 || exit 1
PY="/c/Users/thema/AppData/Local/Python/pythoncore-3.14-64/python.exe"

echo "STAGE: AST linear probe, US8K folds 1-5   [$(date '+%F %H:%M')]"
"$PY" scripts/run_queue.py --config configs/ast_frozen_us8k.yaml \
    --models ast_frozen --folds 1 2 3 4 5 --epochs 20 --lr 0.001 --out results_ast
echo "AST_ALL_DONE  [$(date '+%F %H:%M')]"
