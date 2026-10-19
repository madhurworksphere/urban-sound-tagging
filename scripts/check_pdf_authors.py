"""Verify the compiled PDFs carry the intended author and no stray identifiers.

Run before publishing: a scrub that only edits the .tex sources is worthless if
a stale PDF with the old names is what actually gets pushed.
"""
from __future__ import annotations

import glob
import sys

import pymupdf

REGNOS = ("23BCT0004", "23BCT0067", "23BCT0101")
EXPECTED = "Madhur Yadav"


def main() -> int:
    bad = 0
    for path in sorted(glob.glob("report/*.pdf")):
        text = "".join(page.get_text() for page in pymupdf.open(path))
        found = sum(text.count(r) for r in REGNOS)
        named = EXPECTED in text
        status = "OK" if found == 0 and named else "CHECK"
        if status == "CHECK":
            bad += 1
        print("%-5s %-34s regnos=%d  author_present=%s"
              % (status, path, found, named))
    print("\n%d file(s) need attention" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
