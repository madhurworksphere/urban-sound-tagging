"""Convert justified p{} table columns to ragged-right R{} in a LaTeX file.

Narrow justified table cells hyphenate badly on slides ("In-terspeech",
"eval-uated"). This rewrites only the column specification of each tabular,
never the cell contents.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

def main(path: str) -> int:
    p = Path(path)
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    n = 0
    # Work line-wise. A regex over the spec fails because the column widths
    # themselves contain braces -- p{0.3\textwidth} -- so [^}]* stops early.
    # Column specs are written on the \begin{tabular} line in this document.
    for i, line in enumerate(lines):
        if "\\begin{tabular}" in line and "p{" in line:
            lines[i] = line.replace("p{", "R{")
            n += 1
    p.write_text("".join(lines), encoding="utf-8")
    print("rewrote %d tabular column specs in %s" % (n, p.name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
