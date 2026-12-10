#!/usr/bin/env bash
# Supervisor for the AST linear probe: does not return until all five folds
# have a metrics.json, or until it has exhausted its attempt budget.
#
# ast_folds.sh gives each fold three tries and then moves on.  This sits above
# it: once that driver has exited (normally or not), the supervisor re-runs
# whatever is still missing, and keeps doing so.  It also watches for a stalled
# fold -- the AST fine-tune degraded from 12 to 45 min/epoch before dying, so a
# run whose log has not advanced in STALL_MIN minutes is killed and retried
# rather than left to hold the machine for hours.
#
# Safe to run alongside the driver: it waits for an idle machine first, and
# skips any fold that already has a metrics.json.

cd /c/Users/thema/Downloads/G2 || exit 1
PY="/c/Users/thema/AppData/Local/Python/pythoncore-3.14-64/python.exe"
OUT=results_ast
FOLDS="1 2 3 4 5"
MAX_ROUNDS=12
STALL_MIN=25

export DISABLE_KERNEL_MAPPING=1
export HF_HUB_OFFLINE=1

missing () {
    local f out=""
    for f in $FOLDS; do
        [ -f "$OUT/astfrozen_ast_frozen_seed42_fold${f}/metrics.json" ] || out="$out $f"
    done
    echo "$out"
}

python_running () { tasklist //FI "IMAGENAME eq python.exe" 2>/dev/null | grep -q python.exe; }

# Stay out of the way until the driver has finished.  It signals completion
# with AST_FOLDS_DONE; if it dies without printing that, fall through once the
# machine has been free of python for six minutes -- comfortably longer than
# the driver's own 120s pause between folds, so the two never overlap.
echo "[$(date '+%F %H:%M:%S')] supervisor up; waiting for the driver to finish"
quiet=0
while ! grep -q "AST_FOLDS_DONE" ast_folds.log 2>/dev/null; do
    if python_running; then quiet=0; else quiet=$((quiet + 1)); fi
    [ "$quiet" -ge 6 ] && { echo "[$(date '+%F %H:%M:%S')] driver gone without finishing"; break; }
    sleep 60
done
while python_running; do sleep 60; done
echo "[$(date '+%F %H:%M:%S')] machine idle; missing folds:$(missing)"

round=0
while [ -n "$(missing)" ] && [ "$round" -lt "$MAX_ROUNDS" ]; do
    round=$((round + 1))
    for f in $(missing); do
        dir="$OUT/astfrozen_ast_frozen_seed42_fold${f}"
        log="$dir/astfrozen_ast_frozen_seed42_fold${f}.log"
        echo "[$(date '+%F %H:%M:%S')] round $round: fold $f starting"
        "$PY" -m src.train --config configs/ast_frozen_us8k.yaml \
              --model ast_frozen --test-fold "$f" --out "$OUT" \
              > "$OUT/fold${f}_sup_r${round}.stderr" 2>&1 &
        child=$!

        # Watchdog: kill the fold if its log goes quiet for STALL_MIN minutes.
        while kill -0 "$child" 2>/dev/null; do
            sleep 300
            if [ -f "$log" ]; then
                age=$(( ( $(date +%s) - $(stat -c %Y "$log") ) / 60 ))
                if [ "$age" -ge "$STALL_MIN" ]; then
                    echo "[$(date '+%F %H:%M:%S')] fold $f stalled ${age}m -- killing"
                    kill "$child" 2>/dev/null
                    sleep 20
                    kill -9 "$child" 2>/dev/null
                    break
                fi
            fi
        done
        wait "$child" 2>/dev/null
        rc=$?

        if [ -f "$dir/metrics.json" ]; then
            echo "[$(date '+%F %H:%M:%S')] fold $f ok"
        else
            echo "[$(date '+%F %H:%M:%S')] fold $f failed (exit $rc); last lines:"
            tr -d '\r' < "$OUT/fold${f}_sup_r${round}.stderr" \
                | grep -v "it/s\|s/it" | tail -6 | sed 's/^/    /'
        fi
        sleep 60
    done
done

left="$(missing)"
if [ -z "$left" ]; then
    echo "AST_SUPERVISOR_OK  all 5 folds present  [$(date '+%F %H:%M')]"
else
    echo "AST_SUPERVISOR_INCOMPLETE  still missing:$left  after $round rounds  [$(date '+%F %H:%M')]"
fi
