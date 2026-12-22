# US8K-Poly: a synthetic polyphonic urban soundscape benchmark

US8K-Poly is a multi-label sound event tagging benchmark built from
UrbanSound8K source clips. Every soundscape mixes one to four urban sound
events, each of a different class, at random onsets over a pink-noise
background, so its events may or may not overlap. The annotations record the
onset and duration of every event, so the overlap in each soundscape can be
computed exactly and its effect on a classifier measured rather than inferred.
5,905 of the 8,697 soundscapes contain overlapping events.

It was built for, and is described in, *What the Benchmark Can Resolve: A
Multi-Dataset Reassessment of CNN–Transformer Hybrids for Urban Sound Event
Classification* (Yadav and B, Vellore Institute of Technology).

## Contents

| File | What it is |
|---|---|
| `audio/{train,validate,test}/*.wav` | 8,697 soundscapes: 10 s, 22,050 Hz, mono, 16-bit PCM |
| `annotations.csv` | One row per soundscape: split, number of events (`n_events`; the `polyphony` column repeats it), ten 0/1 class-presence columns, and the full event list |
| `make_polyphonic.py` | The generator that produced the audio |
| `SHA256SUMS.txt` | SHA-256 of every file in the archive |
| `LICENSE.txt` | Licence terms |

The `events` column lists, for every event in a soundscape, its class, onset
and duration in seconds, signal-to-background ratio in dB, and the UrbanSound8K
source file. It is a complete mixing manifest.

The `polyphony` column counts the events in a soundscape, not how many of them
overlap. The overlap follows from the `events` column. The paper measures it as
maximum polyphony, the greatest number of events active at any instant
(`scripts/poly_overlap_budget.py --by peak` in the project repository).

## Splits and fold discipline

Source clips are partitioned by UrbanSound8K fold *before* mixing, so no
test recording is heard in training or validation. UrbanSound8K's folds keep
the excerpts of a recording together, with five exceptions among its 1,297
recordings, each time under different labels. One of them, recording 180937,
supplies *jackhammer* clips (fold 1) to the training split and *drilling*
clips (fold 9) to the validation split.

| Split | UrbanSound8K source folds | Soundscapes | 1 event | 2 | 3 | 4 |
|---|---|---:|---:|---:|---:|---:|
| train | 1–8 | 5,997 | 1,517 | 1,527 | 1,445 | 1,508 |
| validate | 9 | 1,200 | 295 | 291 | 314 | 300 |
| test | 10 | 1,500 | 371 | 375 | 390 | 364 |

The 8,697 soundscapes contain 21,704 events drawn from 7,688 distinct source
clips. Each class is present in between 2,107 and 2,246 soundscapes. In 5,905
soundscapes at least two events overlap (train 4,059, validate 818, test 1,028).

## Construction

The generator follows the soundscape-synthesis procedure of Scaper (Salamon et
al., 2017, <https://doi.org/10.1109/WASPAA.2017.8170052>), reimplemented as a
standalone script so that every mixing decision is written to the annotations.
For each soundscape the generator draws the number of events uniformly from
1 to 4. It then picks that many distinct classes, and one source clip per
class from that split's folds. The background is 1/f (pink) noise at a fixed
low level. Each event is scaled to a signal-to-background ratio drawn
uniformly from 0 to 20 dB, then placed at a uniformly random onset. Mixtures
whose peak exceeds 0.99 are normalised to 0.99. Source clips are resampled to
22,050 Hz by linear interpolation. Empty or silent source clips are skipped,
which is why the train split has 5,997 soundscapes rather than 6,000.

## Regenerating instead of downloading

With UrbanSound8K in `data/UrbanSound8K`, the generator reproduces the
benchmark from its default seed (20260905):

    python make_polyphonic.py --us8k-root data/UrbanSound8K --out data/us8k-poly

The generator imports two small modules from the project repository,
<https://github.com/madhurworksphere/urban-sound-tagging>. Run it from a
checkout of that repository.

## Licence

The source clips come from UrbanSound8K (Salamon, Jacoby and Bello, 2014;
<https://doi.org/10.5281/zenodo.1203745>). UrbanSound8K is distributed under
Creative Commons Attribution-NonCommercial 3.0. US8K-Poly is derived from it
and is distributed under the same licence, CC BY-NC 3.0. Use is
non-commercial only, and must attribute both UrbanSound8K and this dataset.

## Citation

Cite the paper above and UrbanSound8K:

> J. Salamon, C. Jacoby and J. P. Bello, "A Dataset and Taxonomy for Urban
> Sound Research," in *Proceedings of the 22nd ACM International Conference on
> Multimedia*, Orlando, USA, 2014, pp. 1041–1044.
