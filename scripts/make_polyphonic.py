"""Build US8K-Poly: a synthetic polyphonic urban soundscape benchmark.

Why this exists
---------------
The project's research question (gap G3) is whether self-attention helps when
several sound sources *overlap*. UrbanSound8K cannot answer it -- every clip has
one foreground event. SONYC-UST can, but its audio proved unobtainable (Zenodo
throttled to 0.04 MB/s). So we synthesise the polyphonic condition from sources
we already hold, which is the same construction the SONYC authors' own Scaper
tool performs for the DCASE soundscape tasks.

What it gives that SONYC does not: exact ground truth -- the class, onset,
duration and SNR of every event. The number of events per clip (1 to 4) is
drawn here, but onsets are random, so the events of a clip need not overlap.
Overlap is measured afterwards from the annotated timing, as maximum polyphony:
the greatest number of events active at once (scripts/poly_overlap_budget.py
--by peak). The "polyphony" column written below is the event count, kept under
that name for compatibility with the released annotations.

Fold discipline
---------------
Source clips are partitioned by UrbanSound8K fold before mixing: soundscapes for
train/val/test are built from disjoint fold groups. UrbanSound8K's folds keep
the excerpts of a recording together with five exceptions among its 1,297
recordings, always under different labels (scripts/split_leakage.py), so no
test recording is heard in training or validation; recording 180937 reaches
both train (jackhammer, fold 1) and validate (drilling, fold 9). Without the
fold partition the benchmark would leak, exactly the way a random split of
UrbanSound8K itself does.

    python scripts/make_polyphonic.py --out data/us8k-poly
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.audio_io import load_audio  # noqa: E402
from src.datasets.urbansound8k import US8K_CLASSES  # noqa: E402

SPLITS = {                      # source folds -> soundscape split
    "train": list(range(1, 9)),
    "validate": [9],
    "test": [10],
}


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise: a far better stand-in for urban ambience than white noise,
    whose flat spectrum would be trivially separable from real events."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    out = np.fft.irfft(spec * scale, n=n)
    peak = np.abs(out).max()
    return out / peak if peak > 0 else out


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def build_split(meta: pd.DataFrame, root: Path, split: str, folds: list[int],
                n_clips: int, sr: int, seconds: float, max_events: int,
                snr_range: tuple[float, float], out_dir: Path, seed: int):
    rng = np.random.default_rng(seed)
    pool = meta[meta["fold"].isin(folds)].reset_index(drop=True)
    by_class = {c: pool[pool["class"] == c].index.to_numpy() for c in US8K_CLASSES}
    by_class = {c: idx for c, idx in by_class.items() if len(idx) > 0}
    length = int(seconds * sr)

    audio_dir = out_dir / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for i in range(n_clips):
        n_events = int(rng.integers(1, max_events + 1))
        classes = rng.choice(list(by_class), size=min(n_events, len(by_class)),
                             replace=False)
        bg = pink_noise(length, rng) * 0.05
        mix = bg.copy()
        target = np.zeros(len(US8K_CLASSES), dtype=np.float32)
        events = []

        for c in classes:
            row = pool.loc[rng.choice(by_class[c])]
            path = root / "audio" / ("fold%d" % int(row["fold"])) / str(row["slice_file_name"])
            try:
                wav, wsr = load_audio(path, mono=True)
            except Exception:
                continue
            x = wav.numpy()[0]
            if wsr != sr:
                # linear resample is adequate: these are already-lossy field
                # recordings and the model consumes 128 mel bands.
                x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * sr / wsr)),
                              np.arange(len(x)), x)
            if len(x) < int(0.1 * sr) or rms(x) < 1e-5:
                continue                      # skip empty or silent sources
            if len(x) > length:
                x = x[:length]

            snr = rng.uniform(*snr_range)
            gain = rms(bg) * (10 ** (snr / 20.0)) / rms(x)
            x = x * gain
            onset = int(rng.integers(0, max(length - len(x), 1)))
            mix[onset:onset + len(x)] += x[: length - onset]
            target[US8K_CLASSES.index(c)] = 1.0
            # Plain str/float, not numpy scalars: repr(np.str_('x')) is
            # "np.str_('x')", which ast.literal_eval cannot parse back.
            events.append({"class": str(c), "onset": round(float(onset) / sr, 3),
                           "duration": round(len(x) / sr, 3), "snr_db": round(float(snr), 1),
                           "source": str(row["slice_file_name"])})

        if not events:
            continue
        peak = np.abs(mix).max()
        if peak > 0.99:
            mix = mix / peak * 0.99

        name = "%s_%05d.wav" % (split, i)
        sf.write(audio_dir / name, mix.astype(np.float32), sr, subtype="PCM_16")
        rows.append({
            "audio_filename": name, "split": split, "n_events": len(events),
            "polyphony": len(events),        # event count, not overlap
            **{"%s_presence" % c: float(target[US8K_CLASSES.index(c)]) for c in US8K_CLASSES},
            "events": str(events),
        })

    df = pd.DataFrame(rows)
    print("  %-9s %5d clips  mean events %.2f  multi-event %d"
          % (split, len(df), df["n_events"].mean(), int((df["n_events"] >= 2).sum())))
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--us8k-root", default="data/UrbanSound8K")
    ap.add_argument("--out", default="data/us8k-poly")
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--max-events", type=int, default=4)
    ap.add_argument("--snr-min", type=float, default=0.0)
    ap.add_argument("--snr-max", type=float, default=20.0)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=1200)
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20260905)
    args = ap.parse_args()

    root = ROOT / args.us8k_root
    meta_path = root / "metadata" / "UrbanSound8K.csv"
    if not meta_path.exists():
        print("UrbanSound8K not found at %s" % root)
        return 1
    meta = pd.read_csv(meta_path)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("building US8K-Poly at %s" % out_dir)
    print("  %.0f s clips, %d Hz, up to %d events per clip, SNR %.0f-%.0f dB"
          % (args.seconds, args.sr, args.max_events, args.snr_min, args.snr_max))
    counts = {"train": args.n_train, "validate": args.n_val, "test": args.n_test}
    frames = []
    for k, (split, folds) in enumerate(SPLITS.items()):
        frames.append(build_split(
            meta, root, split, folds, counts[split], args.sr, args.seconds,
            args.max_events, (args.snr_min, args.snr_max), out_dir,
            seed=args.seed + 1000 * k))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / "annotations.csv", index=False)
    print("wrote %s (%d clips)" % (out_dir / "annotations.csv", len(df)))

    pres = [c for c in df.columns if c.endswith("_presence")]
    print("\nclass balance (positives per split):")
    print(df.groupby("split")[pres].sum().astype(int).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
