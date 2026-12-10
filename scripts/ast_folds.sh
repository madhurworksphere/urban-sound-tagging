#!/usr/bin/env bash
# Finish the AST linear probe, one fold per process.
#
# Why this exists instead of a plain run_queue call:
#
#   The 5-fold queue died after fold 1.  The real cause was not memory: recent
#   transformers routes AST's activation through the `kernels` library, which
#   tries to download an optimised kernel (kernels-community/activation) from
#   the Hugging Face Hub at the point it is first needed.  When that fetch
#   cannot verify the publisher it raises, killing the run mid-training --
#   fold 2 at epoch 19, fold 3 at epoch 10, folds 4 and 5 on their first batch.
#
#   DISABLE_KERNEL_MAPPING=1 makes `kernels` keep each module's original
#   PyTorch forward, so no remote kernel is fetched or executed.  HF_HUB_OFFLINE
#   stops any other hub round-trip; the AST weights are already cached locally.
#   Numerically this is the reference implementation, so results are unaffected.

cd /c/Users/thema/Downloads/G2 || exit 1
PY="/c/Users/thema/AppData/Local/Python/pythoncore-3.14-64/python.exe"
OUT=results_ast

export DISABLE_KERNEL_MAPPING=1
export HF_HUB_OFFLINE=1

run_fold () {
    local fold=$1
    local dir="$OUT/astfrozen_ast_frozen_seed42_fold${fold}"
    if [ -f "$dir/metrics.json" ]; then
        echo "fold $fold -- already done, skipping"
        return 0
    fi
    local attempt rc
    for attempt in 1 2 3; do
        echo "fold $fold -- attempt $attempt starting $(date '+%F %H:%M:%S')"
        "$PY" -m src.train --config configs/ast_frozen_us8k.yaml \
              --model ast_frozen --test-fold "$fold" --out "$OUT" \
              > "$OUT/fold${fold}_attempt${attempt}.stderr" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ] && [ -f "$dir/metrics.json" ]; then
            echo "fold $fold -- ok  $(date '+%F %H:%M:%S')"
            return 0
        fi
        echo "fold $fold -- attempt $attempt FAILED (exit $rc), last lines:"
        grep -v $'\r' "$OUT/fold${fold}_attempt${attempt}.stderr" | tail -5 | sed 's/^/    /'
        sleep 120
    done
    echo "fold $fold -- GAVE UP after 3 attempts"
    return 1
}

for f in 3 4 5 2; do
    run_fold "$f"
    sleep 60
done

echo "AST_FOLDS_DONE  [$(date '+%F %H:%M')]"
