"""Verify every bibliography entry against Crossref.

For each @entry we query Crossref by bibliographic title, then check that the
returned record's title matches closely enough to be the same paper, and compare
the DOI, year and first author. Entries with no DOI field get one proposed.

    python scripts/verify_dois.py                    # report only
    python scripts/verify_dois.py --write            # also fill in missing DOIs

Nothing is written unless --write is passed, and only DOIs whose title match is
above the threshold are ever inserted -- a wrong DOI is worse than none.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "report" / "references.bib"

ENTRY_RE = re.compile(r"@(\w+)\{([^,]+),(.*?)\n\}", re.DOTALL)
FIELD_RE = lambda name: re.compile(r"\b%s\s*=\s*\{(.*?)\}\s*[,\n]" % name, re.DOTALL | re.IGNORECASE)
API = "https://api.crossref.org/works"


def clean(s: str) -> str:
    s = re.sub(r"[{}\\]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", clean(s).lower()).strip()


def field(body: str, name: str) -> str:
    m = FIELD_RE(name).search(body + "\n")
    return clean(m.group(1)) if m else ""


def crossref(title: str, timeout: int = 40):
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 3})
    req = urllib.request.Request(
        "%s?%s" % (API, q),
        headers={"User-Agent": "urban-sound-tagging-bib-check/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["message"]["items"]


def resolve_doi(doi: str, timeout: int = 40):
    """Look a DOI up directly. This is the reliable direction: Crossref's
    bibliographic search is fuzzy and misses venues that register no DOI
    (NeurIPS, ICLR, PMLR), but resolving a DOI we already hold either returns
    the exact record or proves the DOI is wrong."""
    req = urllib.request.Request(
        "%s/%s" % (API, urllib.parse.quote(doi)),
        headers={"User-Agent": "urban-sound-tagging-bib-check/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["message"]


def run_resolve(entries, delay: float) -> int:
    print("resolving the DOIs already present in the bibliography\n")
    bad = 0
    for _kind, key, body in entries:
        doi = field(body, "doi")
        title = field(body, "title")
        if not doi:
            print("%-26s no DOI field (venue registers none: check manually)" % key)
            continue
        try:
            m = resolve_doi(doi)
        except Exception as exc:
            print("%-26s DOI DOES NOT RESOLVE (%s)" % (key, exc))
            bad += 1
            time.sleep(delay)
            continue
        got = clean(" ".join(m.get("title") or [""]))
        sim = difflib.SequenceMatcher(None, norm_title(title), norm_title(got)).ratio()
        yr = ""
        for k in ("published-print", "published-online", "issued"):
            v = m.get(k, {}).get("date-parts", [[None]])[0][0]
            if v:
                yr = str(v)
                break
        flag = "OK  " if sim >= 0.85 else "WRONG PAPER"
        if sim < 0.85:
            bad += 1
        print("%-11s %-26s sim=%.2f year=%s  %s" % (flag, key, sim, yr, got[:52]))
        time.sleep(delay)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve", action="store_true",
                    help="verify DOIs already in the bib by direct lookup")
    ap.add_argument("--write", action="store_true", help="insert verified missing DOIs")
    ap.add_argument("--threshold", type=float, default=0.87,
                    help="minimum title similarity to accept a match")
    ap.add_argument("--delay", type=float, default=0.6)
    ap.add_argument("--out", default="report/doi_check.json")
    args = ap.parse_args()

    text = BIB.read_text(encoding="utf-8")
    entries = ENTRY_RE.findall(text)
    if args.resolve:
        return 1 if run_resolve(entries, args.delay) else 0
    print("checking %d entries against Crossref\n" % len(entries))

    results = []
    for kind, key, body in entries:
        title = field(body, "title")
        year = field(body, "year")
        doi = field(body, "doi")
        author = field(body, "author").split(" and ")[0]
        surname = author.split(",")[0].strip() if "," in author else author.split()[-1] if author else ""

        status, found_doi, sim, note = "ERROR", "", 0.0, ""
        try:
            items = crossref(title)
        except Exception as exc:
            items, note = [], "query failed: %s" % exc

        best = None
        for it in items:
            t = clean(" ".join(it.get("title", []) or [""]))
            s = difflib.SequenceMatcher(None, norm_title(title), norm_title(t)).ratio()
            if best is None or s > best[0]:
                best = (s, it, t)
        if best:
            sim, item, found_title = best
            found_doi = (item.get("DOI") or "").lower()
            cr_year = ""
            for k in ("published-print", "published-online", "issued"):
                if item.get(k, {}).get("date-parts", [[None]])[0][0]:
                    cr_year = str(item[k]["date-parts"][0][0])
                    break
            cr_auth = ""
            if item.get("author"):
                cr_auth = item["author"][0].get("family", "")

            if sim < args.threshold:
                status = "NO MATCH"
                note = "best Crossref hit: %s" % found_title[:70]
            elif doi and doi.lower() == found_doi:
                status = "OK"
            elif doi and doi.lower() != found_doi:
                status = "DOI MISMATCH"
                note = "bib has %s, Crossref says %s" % (doi, found_doi)
            else:
                status = "DOI FOUND"
                note = "propose %s" % found_doi
            if cr_year and year and cr_year != year:
                note += " | year: bib %s vs Crossref %s" % (year, cr_year)
            if surname and cr_auth and surname.lower() not in cr_auth.lower() \
                    and cr_auth.lower() not in surname.lower():
                note += " | first author: bib %s vs Crossref %s" % (surname, cr_auth)

        results.append({"key": key, "status": status, "similarity": round(sim, 3),
                        "bib_doi": doi, "crossref_doi": found_doi,
                        "title": title, "note": note})
        print("%-14s %-24s sim=%.2f  %s" % (status, key[:24], sim, note[:74]))
        time.sleep(args.delay)

    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("\nsummary: " + "  ".join("%s=%d" % kv for kv in sorted(counts.items())))

    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote %s" % (ROOT / args.out))

    if args.write:
        n = 0
        for r in results:
            if r["status"] != "DOI FOUND" or not r["crossref_doi"]:
                continue
            pat = re.compile(r"(@\w+\{%s,)" % re.escape(r["key"]))
            m = pat.search(text)
            if not m:
                continue
            # Insert the doi field immediately after the entry key line.
            insert = "\n  doi       = {%s}," % r["crossref_doi"]
            text = text[:m.end()] + insert + text[m.end():]
            n += 1
        if n:
            BIB.write_text(text, encoding="utf-8")
            print("inserted %d DOIs into references.bib" % n)

    bad = [r for r in results if r["status"] in ("NO MATCH", "DOI MISMATCH", "ERROR")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
