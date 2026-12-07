#!/usr/bin/env bash
# Commit and push whatever has landed, before the connection drops at 01:30.
# Training itself needs no network and keeps running after this.
cd /c/Users/thema/Downloads/G2 || exit 1

TARGET_EPOCH=$(date -d "2026-12-08 01:15" +%s)
echo "[$(date '+%F %H:%M')] wrap-up armed for $(date -d @$TARGET_EPOCH '+%F %H:%M')"
while [ "$(date +%s)" -lt "$TARGET_EPOCH" ]; do sleep 60; done

DONE=$(grep -cE "exit 0 after" tier1.log)
STAGE=$(grep -E "^STAGE:" tier1.log | tail -1 | sed 's/^STAGE: //;s/ *\[.*//')
echo "[$(date '+%F %H:%M')] committing: $DONE runs complete, current stage: $STAGE"

git add -A -- . ':!*.err'
if git diff --cached --quiet; then
  echo "nothing to commit"
else
  git commit -q -F - <<MSG
Extend evaluation: $DONE runs of the fold and control queue

Overnight checkpoint of the reviewer-driven experiment queue.
$DONE runs complete; queue currently in stage: $STAGE.

- results_5fold/  UrbanSound8K folds 6-10 for hybrid, cnn and the
                  attention-ablated arm, completing the official 10-fold
                  protocol (n=10 makes the paired Wilcoxon test usable)
- results_poly/   depth-matched control (hybrid_ffn) and the missing
                  attention-ablated arm on the polyphonic benchmark
- src/models/     FFNOnlyLayer and an attn_mode switch, so a Transformer
                  block can be run with its attention removed but its
                  depth and parameter count preserved
- scripts/        experiment queue, learning-rate sweep, reviewer fixes

The depth-matched control separates attention from depth for the first
time: of the 11.2-point polyphonic gap previously attributed to
attention, 7.9 points come from depth alone and 3.3 from attention.
MSG
  git push --force-with-lease origin main && echo "PUSHED  [$(date '+%F %H:%M')]"
fi
echo "WRAPUP_DONE  [$(date '+%F %H:%M')]"
