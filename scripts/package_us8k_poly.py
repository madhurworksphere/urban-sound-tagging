"""Package US8K-Poly for a Zenodo deposit.

Writes data/release/US8K-Poly.zip containing the audio, the annotations
(mixing manifest), the generator, the dataset README, a licence file and
SHA-256 checksums of every member. WAV files are stored uncompressed: 16-bit
PCM barely deflates, and storing keeps the archive fast to build and read.

    python scripts/package_us8k_poly.py
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "US8K-Poly"
OUT = ROOT / "data" / "release" / "US8K-Poly.zip"

LICENSE = """US8K-Poly is derived from UrbanSound8K (Salamon, Jacoby and Bello, 2014,
https://doi.org/10.5281/zenodo.1203745), which is distributed under the
Creative Commons Attribution-NonCommercial 3.0 licence. US8K-Poly is
distributed under the same licence:
https://creativecommons.org/licenses/by-nc/3.0/
Use is non-commercial only and must attribute both UrbanSound8K and US8K-Poly.
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    wavs = sorted(SRC.glob("audio/*/*.wav"))
    if len(wavs) != 8697:
        print("expected 8697 soundscapes, found %d" % len(wavs))
        return 1
    extra = {
        "annotations.csv": (SRC / "annotations.csv").read_bytes(),
        "make_polyphonic.py": (ROOT / "scripts" / "make_polyphonic.py").read_bytes(),
        "README.md": (ROOT / "release" / "us8k-poly" / "README.md").read_bytes(),
        "LICENSE.txt": LICENSE.encode("utf-8"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".partial")
    sums = []
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for name, data in extra.items():
            z.writestr("US8K-Poly/" + name, data, compress_type=zipfile.ZIP_DEFLATED)
            sums.append((sha256(data), name))
        for i, w in enumerate(wavs, 1):
            rel = w.relative_to(SRC).as_posix()
            data = w.read_bytes()
            z.writestr("US8K-Poly/" + rel, data, compress_type=zipfile.ZIP_STORED)
            sums.append((sha256(data), rel))
            if i % 1000 == 0:
                print("  %d / %d" % (i, len(wavs)), flush=True)
        z.writestr("US8K-Poly/SHA256SUMS.txt",
                   "".join("%s  %s\n" % s for s in sums), compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(OUT)
    digest = hashlib.sha256()
    with open(OUT, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    print("wrote %s, %.2f GB, sha256 %s" % (OUT, OUT.stat().st_size / 1e9, digest.hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
