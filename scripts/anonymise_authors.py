"""Replace team registration numbers with a single author name.

The reports were drafted with three registration numbers on every title page.
Only the repository owner consented to publication, so the other identifiers
are removed rather than published. Run once before pushing.

    python scripts/anonymise_authors.py --name "Madhur Yadav"
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGNOS = ["23BCT0004", "23BCT0067", "23BCT0101"]

# Author blocks as they appear across the documents, longest first so that a
# compound pattern is replaced before its individual parts are.
PATTERNS = [
    r"23BCT0004\s*\\quad\\textbullet\\quad\s*23BCT0067\s*\\quad\\textbullet\\quad\s*23BCT0101",
    r"23BCT0004\s*\\quad\s*\\textbullet\s*23BCT0067\s*\\quad\\textbullet\s*23BCT0101",
    r"23BCT0004\s*\\and\s*23BCT0067\s*\\and\s*23BCT0101",
    r"23BCT0004\s*\\quad\s*23BCT0067\s*\\quad\s*23BCT0101",
    r"23BCT0004,\s*23BCT0067,\s*23BCT0101",
    r"23BCT0004\s*\\textbullet\\?\s*23BCT0067\s*\\textbullet\\?\s*23BCT0101",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = list(ROOT.glob("report/*.tex")) + [ROOT / "README.md"]
    total = 0
    for path in targets:
        if not path.exists():
            continue
        s = original = path.read_text(encoding="utf-8")
        for pat in PATTERNS:
            s = re.sub(pat, args.name, s)
        # Any stragglers: a lone registration number becomes the name, and a
        # leftover separator run is collapsed.
        for r in REGNOS:
            s = s.replace(r, args.name)
        s = re.sub(r"(%s)(\s*(?:\\quad|\\and|\\textbullet|,|\s)+\1)+"
                   % re.escape(args.name), args.name, s)
        if s != original:
            total += 1
            print("%-34s updated" % path.relative_to(ROOT))
            if not args.dry_run:
                path.write_text(s, encoding="utf-8")

    print("\n%d file(s) %s" % (total, "would change" if args.dry_run else "changed"))
    leftovers = []
    for path in targets:
        if path.exists() and any(r in path.read_text(encoding="utf-8") for r in REGNOS):
            leftovers.append(path.name)
    print("remaining registration numbers: %s" % (", ".join(leftovers) or "none"))
    return 1 if leftovers and not args.dry_run else 0


if __name__ == "__main__":
    sys.exit(main())
