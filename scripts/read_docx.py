"""Plain-text extraction from a .docx, preserving paragraph and table structure.

Used to read the assignment brief without adding python-docx as a dependency.
"""
from __future__ import annotations

import re
import sys
import zipfile
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def para_text(p) -> str:
    parts = []
    for node in p.iter():
        if node.tag == W + "t":
            parts.append(node.text or "")
        elif node.tag == W + "tab":
            parts.append("\t")
        elif node.tag == W + "br":
            parts.append("\n")
    return "".join(parts)


def main(path: str) -> int:
    z = zipfile.ZipFile(path)
    root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    out = []
    for child in body:
        if child.tag == W + "p":
            t = para_text(child).rstrip()
            if t:
                out.append(t)
        elif child.tag == W + "tbl":
            out.append("--- TABLE ---")
            for tr in child.findall(W + "tr"):
                cells = []
                for tc in tr.findall(W + "tc"):
                    txt = " ".join(para_text(p).strip()
                                   for p in tc.findall(W + "p")).strip()
                    cells.append(txt)
                out.append(" | ".join(cells))
            out.append("--- END TABLE ---")
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
