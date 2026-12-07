#!/usr/bin/env bash
# SONYC-UST training -- reviewer must-fix #3 (real multi-label sensor audio).
#
# This stage is what turns the paper from "validated on a synthetic benchmark"
# into "validated on real deployment audio", so it is worth the wait. It idles
# until two preconditions are met rather than racing them:
#
#   1. the Tier-1 queue has released the GPU, and
#   2. the SONYC audio download has finished.
#
# It then sanity-checks that the loader can actually decode a real clip before
# committing ~14 h of GPU time -- the annotations were validated months ago,
# but the audio has never been read.

cd /c/Users/thema/Downloads/G2 || exit 1
PY="/c/Users/thema/AppData/Local/Python/pythoncore-3.14-64/python.exe"

echo "[$(date '+%F %H:%M')] waiting for the Tier-1 queue to release the GPU"
while ! grep -q "TIER_ALL_DONE" tier1.log 2>/dev/null; do sleep 300; done
echo "[$(date '+%F %H:%M')] Tier-1 done"

echo "[$(date '+%F %H:%M')] waiting for the SONYC download"
while ! grep -qE "ready: point --data-root|part\(s\) failed" sonyc_dl.log 2>/dev/null; do
  sleep 300
done
echo "[$(date '+%F %H:%M')] download finished; shards complete: $(ls data/_archives/.completed/ 2>/dev/null | wc -l)/19"

# --- precondition: the loader must be able to read real audio ---------------
echo "[$(date '+%F %H:%M')] sanity-checking the SONYC loader against real audio"
"$PY" - <<'PYEOF'
import sys
from src.datasets import SonycUST
from src.features import FeatureConfig

feat = FeatureConfig(clip_seconds=10.0)
ok = True
for split in ("train", "validate", "test"):
    try:
        ds = SonycUST(root="data/sonyc-ust", split=split, feat=feat)
    except Exception as exc:
        print("  %-9s FAILED to build: %s" % (split, exc)); ok = False; continue
    missing = 0
    for i in range(min(40, len(ds))):
        try:
            wav, y = ds[i]
            if wav.shape[-1] == 0:
                missing += 1
        except Exception:
            missing += 1
    print("  %-9s %5d clips | %d/40 sampled clips unreadable" % (split, len(ds), missing))
    if missing > 4:
        ok = False
print("LOADER_OK" if ok else "LOADER_FAILED")
sys.exit(0 if ok else 1)
PYEOF

if [ $? -ne 0 ]; then
  echo "[$(date '+%F %H:%M')] SONYC audio is not readable; aborting rather than burning GPU time"
  echo "SONYC_ABORTED"
  exit 1
fi

# --- training ---------------------------------------------------------------
# ~13.5k training clips at 10 s, so roughly 3.5 h per arm.
for MODEL in hybrid cnn hybrid_ffn hybrid_noattn; do
  echo "======================================================================"
  echo "STAGE: SONYC $MODEL   [$(date '+%F %H:%M')]"
  echo "======================================================================"
  "$PY" scripts/run_queue.py --config configs/sonyc_hybrid.yaml \
      --models "$MODEL" --epochs 30 --lr 0.0003 --out results_sonyc
done

echo "======================================================================"
echo "SONYC_ALL_DONE  [$(date '+%F %H:%M')]"
echo "======================================================================"
