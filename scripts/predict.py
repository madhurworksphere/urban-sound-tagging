"""Command-line inference -- the reproducible counterpart to the web demo.

    python scripts/predict.py clip.wav
    python scripts/predict.py data/UrbanSound8K/audio/fold1/*.wav --json out.json
    python scripts/predict.py clip.wav --figure analysis.png

Useful in the Review-2 walkthrough when a terminal is more convincing than a
browser, and for scoring a directory of clips without a GUI in the loop.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import Classifier, find_checkpoint  # noqa: E402
from src.utils import save_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Classify audio clips")
    ap.add_argument("inputs", nargs="+", help="audio files, directories, or globs")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--results", default="results_5fold")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top", type=int, default=3, help="classes to print per clip")
    ap.add_argument("--json", default=None, help="write all scores to this file")
    ap.add_argument("--figure", default=None, help="save the analysis figure (single clip)")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else find_checkpoint(args.results)
    if ckpt is None or not Path(ckpt).exists():
        print("No checkpoint found. Train a model first, or pass --checkpoint.")
        return 1

    files: list[Path] = []
    for item in args.inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(p.rglob("*.wav"))
        elif any(ch in item for ch in "*?["):
            files += [Path(x) for x in sorted(glob.glob(item))]
        elif p.exists():
            files.append(p)
        else:
            print("skipping (not found): %s" % item)
    if not files:
        print("no audio files matched")
        return 1

    clf = Classifier(ckpt, device=args.device)
    print("checkpoint : %s" % ckpt)
    print("model      : %s  (%d classes, %s)"
          % (clf.model_name, len(clf.classes),
             "multi-label" if clf.multi_label else "single-label"))
    print("-" * 72)

    records = []
    for f in files:
        try:
            pred = clf.predict_file(f)
        except Exception as exc:
            print("%-34s ERROR %s" % (f.name[:34], exc))
            continue
        ranked = pred.ranked()
        print("%-34s %s" % (f.name[:34], pred.summary()))
        for c, s, fires in ranked[: args.top]:
            print("      %-24s %.3f%s" % (c, s, "  <-- fires" if fires else ""))
        records.append({"file": str(f), "summary": pred.summary(),
                        "scores": {c: float(s) for c, s, _ in ranked}})
        if args.figure and len(files) == 1:
            sys.path.insert(0, str(ROOT / "demo"))
            import base64

            from app import render_figure  # noqa: E402
            data = render_figure(pred).split(",", 1)[1]
            Path(args.figure).write_bytes(base64.b64decode(data))
            print("figure -> %s" % args.figure)

    if args.json:
        save_json({"checkpoint": str(ckpt), "model": clf.model_name,
                   "classes": clf.classes, "predictions": records}, args.json)
        print("-" * 72)
        print("wrote %s (%d clips)" % (args.json, len(records)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
