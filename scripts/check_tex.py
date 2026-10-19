"""Structural sanity check on the report before compiling it.

Verifies environment balance, brace balance, and that every \\citep key resolves
to a bibliography entry (and that no entry is left uncited, which would silently
drop it from the count of surveyed papers).

    python scripts/check_tex.py
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_FILES = [ROOT / "report" / "review1.tex", ROOT / "report" / "review2.tex"]
BIB = ROOT / "report" / "references.bib"

BEGIN = re.compile(r"\\begin\{([A-Za-z]+\*?)\}")
END = re.compile(r"\\end\{([A-Za-z]+\*?)\}")
CITE = re.compile(r"\\cite[tp]?\{([^}]*)\}")
ENTRY = re.compile(r"@\w+\{([^,]+),")
SEMINAL = re.compile(r"note\s*=\s*\{SEMINAL", re.IGNORECASE)
YEAR = re.compile(r"year\s*=\s*\{(\d{4})\}")


def main() -> int:
    tex = ""
    for t in TEX_FILES:
        if t.exists():
            tex += t.read_text(encoding="utf-8") + "\n"
        else:
            print("note: %s not present yet" % t.name)
    # Pull in \input files so their environments and citations are checked too.
    for inc in re.findall(r"\\input\{([^}]+)\}", tex):
        p_inc = ROOT / "report" / (inc if inc.endswith(".tex") else inc + ".tex")
        if p_inc.exists():
            tex += p_inc.read_text(encoding="utf-8") + "\n"
        else:
            print("MISSING \\input target: %s" % p_inc)
    bib = BIB.read_text(encoding="utf-8")
    problems = []

    begins = collections.Counter(BEGIN.findall(tex))
    ends = collections.Counter(END.findall(tex))
    for env in sorted(set(begins) | set(ends)):
        if begins[env] != ends[env]:
            problems.append("environment '%s': %d begin, %d end" % (env, begins[env], ends[env]))

    depth = 0
    for i, ch in enumerate(tex):
        escaped = i > 0 and tex[i - 1] == "\\"
        if ch == "{" and not escaped:
            depth += 1
        elif ch == "}" and not escaped:
            depth -= 1
            if depth < 0:
                problems.append("closing brace with no opener near offset %d" % i)
                break
    if depth != 0:
        problems.append("brace depth at end of file is %d (should be 0)" % depth)

    cited = set()
    for group in CITE.findall(tex):
        cited |= {k.strip() for k in group.split(",") if k.strip()}
    entries = set(ENTRY.findall(bib))

    missing = sorted(cited - entries)
    uncited = sorted(entries - cited)
    if missing:
        problems.append("cited but absent from references.bib: %s" % ", ".join(missing))
    if uncited:
        problems.append("in references.bib but never cited (will not appear in the "
                        "reference list, reducing the surveyed count): %s" % ", ".join(uncited))

    # Recency audit against the review guideline.
    blocks = re.split(r"(?=@\w+\{)", bib)
    total = seminal = recent = 0
    for b in blocks:
        m = ENTRY.search(b)
        if not m:
            continue
        total += 1
        y = YEAR.search(b)
        year = int(y.group(1)) if y else 0
        if SEMINAL.search(b):
            seminal += 1
        elif year >= 2021:
            recent += 1
    counted = total - seminal
    pct = (100.0 * recent / counted) if counted else 0.0

    print("environments : %d kinds balanced" % len(set(begins) | set(ends)))
    print("bib entries  : %d total (%d marked seminal/exempt)" % (total, seminal))
    print("recency      : %d/%d non-exempt entries from 2021 or later (%.0f%%, floor is 70%%)"
          % (recent, counted, pct))
    print("minimum count: %d/25 %s" % (total, "OK" if total >= 25 else "BELOW FLOOR"))

    if total < 25:
        problems.append("fewer than 25 references: the literature-survey criterion "
                        "is capped at 50%% of its marks")
    if pct < 70:
        problems.append("recency below the 70%% floor")

    if problems:
        print("\n%d problem(s):" % len(problems))
        for p in problems:
            print("  - %s" % p)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
