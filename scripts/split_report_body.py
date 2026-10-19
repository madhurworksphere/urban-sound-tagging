"""Extract the Review-1 report body into a shared include file.

Both renderings of the report -- review1.tex (portrait, A4) and
review1_landscape.tex (landscape, colour, presentation style) -- must show the
same words. Keeping two copies of 7000 words guarantees they drift; the deck
built separately had already lost 62% of the content. So the body lives in
review1_body.tex and both documents \\input it.

Run once; afterwards edit review1_body.tex for content and the two wrappers only
for layout.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "report"

HEADER = (
    "% ---------------------------------------------------------------------\n"
    "% Shared body of the Review-1 report.\n"
    "% Included by BOTH review1.tex (portrait A4) and review1_landscape.tex\n"
    "% (landscape presentation). Edit content HERE only, so the two renderings\n"
    "% cannot drift apart.\n"
    "% ---------------------------------------------------------------------\n\n"
)


def main() -> int:
    src_path = REPORT / "review1.tex"
    body_path = REPORT / "review1_body.tex"
    src = src_path.read_text(encoding="utf-8")

    begin = "\\begin{abstract}"
    end = "\\bibliographystyle"
    if begin not in src or end not in src:
        print("could not find body boundaries in review1.tex")
        return 1
    if "\\input{review1_body}" in src:
        print("review1.tex already uses the shared body; nothing to do")
        return 0

    start_i = src.index(begin)
    end_i = src.index(end)
    body = src[start_i:end_i].rstrip()

    body_path.write_text(HEADER + body + "\n", encoding="utf-8")
    src_path.write_text(src[:start_i] + "\\input{review1_body}\n\n" + src[end_i:],
                        encoding="utf-8")
    print("wrote %s (%d chars)" % (body_path.name, len(body)))
    print("review1.tex now includes it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
