"""Download and extract the datasets from their official Zenodo records.

    python scripts/download_data.py --dataset us8k
    python scripts/download_data.py --dataset sonyc --parts annotations audio-validate

Nothing is downloaded without --yes; run without it first to see the sizes.
Downloads resume if interrupted, and each archive is checked for the expected
top-level contents after extraction.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Official Zenodo records:
#   UrbanSound8K    -> https://zenodo.org/record/1203745
#   SONYC-UST v2.3  -> https://zenodo.org/record/3966543
DATASETS = {
    "us8k": {
        "dest": "data/UrbanSound8K",
        "record": "https://zenodo.org/record/1203745",
        "expect": ["metadata/UrbanSound8K.csv", "audio/fold1"],
        "parts": {
            "all": ("https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz",
                    5_900_000_000, "UrbanSound8K.tar.gz"),
        },
    },
    "esc50": {
        "dest": "data/ESC-50",
        "record": "https://github.com/karolpiczak/ESC-50",
        "expect": ["meta/esc50.csv", "audio"],
        # Published as a single GitHub archive, not on Zenodo. The tree is
        # nested under ESC-50-master/, which extract() flattens.
        "parts": {
            "all": ("https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",
                    645_000_000, "ESC-50-master.zip"),
        },
    },
    "sonyc": {
        "dest": "data/sonyc-ust",
        "record": "https://zenodo.org/record/3966543",
        "expect": ["annotations.csv", "audio"],
        "parts": {
            "annotations": ("https://zenodo.org/records/3966543/files/annotations.csv",
                            3_000_000, "annotations.csv"),
            "taxonomy": ("https://zenodo.org/records/3966543/files/dcase-ust-taxonomy.yaml",
                         10_000, "dcase-ust-taxonomy.yaml"),
            # The audio is published as 19 shards (audio-0 .. audio-18), not one
            # archive; roughly 13.7 GB in total. Each extracts into audio/.
            **{
                "audio-%d" % i: ("https://zenodo.org/records/3966543/files/audio-%d.tar.gz" % i,
                                 366_000_000 if i == 18 else 719_000_000,
                                 "audio-%d.tar.gz" % i)
                for i in range(19)
            },
        },
        "groups": {"audio": ["audio-%d" % i for i in range(19)]},
    },
}


def expand_parts(spec: dict, parts: list[str]) -> list[str]:
    """Expand group names (e.g. 'audio') into their member parts."""
    groups = spec.get("groups", {})
    out: list[str] = []
    for p in parts:
        out.extend(groups.get(p, [p]))
    return out


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "%.1f %s" % (n, unit)
        n /= 1024.0
    return str(n)


def download(url: str, path: Path, expected: int, retries: int = 8) -> None:
    """Download with resume and retry.

    Retries matter here: a long Zenodo transfer running alongside training died
    with MemoryError when the Windows commit limit was exhausted. Losing 5 GB of
    progress to a transient condition is not acceptable, so every attempt
    resumes from the bytes already on disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size >= expected * 0.95:
        print("  already present: %s (%s)" % (path.name, human(path.stat().st_size)))
        return
    print("  downloading %s -> %s" % (url, path))
    tmp = path.with_suffix(path.suffix + ".part")

    for attempt in range(1, retries + 1):
        start = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "urban-sound-tagging/1.0"})
        if start:
            req.add_header("Range", "bytes=%d-" % start)
            print("  resuming at %s (attempt %d/%d)" % (human(start), attempt, retries))
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                # If we asked for a range but the server answered 200 rather than
                # 206, it is sending the whole file from byte 0. Appending that to
                # what we already have would silently corrupt the archive, so
                # restart the file instead.
                append = bool(start)
                if start and resp.status != 206:
                    print("  server ignored Range (HTTP %s); restarting this file"
                          % resp.status)
                    start, append = 0, False
                total = int(resp.headers.get("Content-Length", 0)) + start
                done = start
                with open(tmp, "ab" if append else "wb") as fh:
                    while True:
                        # 256 KB rather than 1 MB: smaller transient allocations
                        # survive a tight commit limit.
                        chunk = resp.read(1 << 18)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            sys.stdout.write("\r  %5.1f%%  %s / %s"
                                             % (100.0 * done / total, human(done),
                                                human(total)))
                            sys.stdout.flush()
            print()
            # A premature close looks exactly like a clean finish -- read() just
            # returns b"". Zenodo drops these transfers routinely, so only treat
            # the attempt as done when the bytes on disk match the expected size;
            # otherwise fall through and let the next attempt resume.
            if tmp.stat().st_size >= expected * 0.98:
                break
            print("  connection closed early at %s of %s"
                  % (human(tmp.stat().st_size), human(expected)))
            if attempt == retries:
                break
        except (MemoryError, OSError, urllib.error.URLError) as exc:
            print("\n  attempt %d failed (%s: %s)" % (attempt, type(exc).__name__, exc))
            if attempt == retries:
                raise
        wait = min(30, 2 ** attempt)
        print("  retrying in %ds" % wait)
        time.sleep(wait)

    got = tmp.stat().st_size
    if got < expected * 0.98:
        raise IOError("%s is only %s, expected about %s -- rerun to resume"
                      % (tmp.name, human(got), human(expected)))
    tmp.replace(path)


def extract(archive: Path, dest: Path) -> None:
    print("  extracting %s" % archive.name)
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix in {".gz", ".tgz"} or archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(dest, filter="data")
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:
        shutil.copy2(archive, dest / archive.name)
    # The SONYC audio ships as 19 shards, each of which unpacks to its own
    # top-level directory (audio-0/, audio-1/, ...). The dataset loader expects
    # a single audio/ tree, so merge them. Same-volume renames, so this is fast
    # and does not need 12 GB of free space to copy into.
    for shard in sorted(dest.glob("audio-*")):
        if not shard.is_dir():
            continue
        merged = dest / "audio"
        merged.mkdir(exist_ok=True)
        for child in shard.iterdir():
            target = merged / child.name
            if not target.exists():
                shutil.move(str(child), str(target))
        if not any(shard.iterdir()):
            shard.rmdir()

    # Some Zenodo tarballs nest one extra directory; flatten that case too.
    entries = [p for p in dest.iterdir() if p.name != archive.name]
    if len(entries) == 1 and entries[0].is_dir() and entries[0].name != "audio":
        inner = entries[0]
        for child in list(inner.iterdir()):
            target = dest / child.name
            if not target.exists():
                shutil.move(str(child), str(target))
        if not any(inner.iterdir()):
            inner.rmdir()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--parts", nargs="*", default=None,
                    help="which files to fetch (default: all parts)")
    ap.add_argument("--dest", default=None)
    ap.add_argument("--yes", action="store_true", help="actually download")
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    dest = ROOT / (args.dest or spec["dest"])
    parts = expand_parts(spec, args.parts or list(spec.get("groups") or spec["parts"]))
    total = sum(spec["parts"][p][1] for p in parts if p in spec["parts"])

    print("dataset : %s" % args.dataset)
    print("record  : %s" % spec["record"])
    print("target  : %s" % dest)
    print("parts   : %s" % ", ".join(parts))
    print("size    : approximately %s to download" % human(total))
    free = shutil.disk_usage(ROOT).free
    print("free    : %s on this volume" % human(free))
    if free < total * 2.2:
        print("WARNING: extraction needs roughly 2.2x the archive size; space looks tight.")

    if not args.yes:
        print("\nDry run. Re-run with --yes to download.")
        return 0

    cache = ROOT / "data" / "_archives"
    done_dir = cache / ".completed"
    done_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for name in parts:
        if name not in spec["parts"]:
            print("unknown part '%s'; known: %s" % (name, ", ".join(spec["parts"])))
            return 2
        url, size, filename = spec["parts"][name]
        # A completion marker is essential: archives are deleted after extraction
        # to save disk, so without it a resumed run re-downloads gigabytes that
        # are already unpacked.
        marker = done_dir / (name + ".done")
        if marker.exists():
            print("\n[%s] already extracted (%s)" % (name, marker.read_text().strip()))
            continue
        print("\n[%s]" % name)
        archive = cache / filename
        try:
            download(url, archive, size)
            if filename.endswith((".tar.gz", ".zip", ".tgz")):
                extract(archive, dest)
                if not args.keep_archives:
                    archive.unlink(missing_ok=True)
            else:
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(archive, dest / filename)
        except Exception as exc:
            # One bad shard must not abandon the remaining eighteen.
            print("  [%s] FAILED: %s: %s" % (name, type(exc).__name__, exc))
            failures.append(name)
            continue
        marker.write_text("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), filename))

    if failures:
        print("\n%d part(s) failed: %s" % (len(failures), ", ".join(failures)))
        print("re-run the same command to retry only those (completed parts are skipped).")

    print("\nverifying expected contents:")
    ok = True
    for rel in spec["expect"]:
        p = dest / rel
        print("  %-38s %s" % (rel, "found" if p.exists() else "MISSING"))
        ok &= p.exists()
    if not ok:
        print("\nSome expected files are missing -- inspect %s before training." % dest)
        return 1
    print("\nready: point --data-root at %s" % dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
