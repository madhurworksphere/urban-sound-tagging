"""Macro-AUPRC on US8K-Poly by event overlap, at 30 and 60 epochs, three seeds.

Two partitions of the 1500 test clips:

  count  the number of events mixed into the clip (1-4). Onsets are random, so
         these events need not overlap in time.
  peak   the largest number of events active at the same instant, computed from
         the onsets and durations in annotations.csv.

With --by peak a paired clip bootstrap also compares each margin between the
clips with overlap (peak >= 2) and those without. Every draw resamples the test
clips and averages the three seeds, so the interval covers the sampling of clips
and not training variation.

Usage:  python scripts/poly_overlap_budget.py [--by count|peak] [--n 5000] [--json out.json]
"""
import argparse, ast, json, os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get('G2_ROOT') or ROOT      # where the result directories live
sys.path.insert(0, ROOT)
from scripts.sonyc_bootstrap import ap
from src.metrics import multi_label_metrics

SEEDS = (42, 1, 2)
ARMS = ('cnn', 'hybrid', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512')
PAIRS = (('hybrid', 'cnn'), ('hybrid', 'hybrid_ffn'), ('hybrid', 'hybrid_ffn512'))


def peak_overlap(events):
    """Largest number of events active at one instant."""
    e = ast.literal_eval(events)
    edges = sorted([(x['onset'], 1) for x in e] + [(x['onset'] + x['duration'], -1) for x in e])
    active = peak = 0
    for _, step in edges:                 # an end sorts before a start at the same instant
        active += step
        peak = max(peak, active)
    return peak


def composition(ann):
    """Clips per split by event count and by peak overlap."""
    out = {}
    for split, d in ann.groupby('split'):
        t = pd.crosstab(d['n_events'], d['peak'])
        out[split] = {'clips': len(d), 'overlapping': int((d['peak'] >= 2).sum()),
                      'by_count_then_peak': {str(i): {str(c): int(t.loc[i, c]) for c in t} for i in t.index}}
        print('\n', split, len(d), 'clips,', out[split]['overlapping'], 'with overlapping events')
        print(t.to_string())
    return out


def bootstrap(runs, y, peak, n):
    """Margin on clips with overlap, without it, and the difference, in points."""
    pairs = [(p, q) for p, q in PAIRS if p in runs and q in runs]
    def macro(z, i):
        return np.nanmean([ap(y[i, c], z[i, c]) for c in range(y.shape[1])])

    def margins(i):
        parts = (i[peak[i] == 1], i[peak[i] >= 2])
        m = {a: [100 * np.mean([macro(z, p) for z in runs[a]]) for p in parts] for a in runs}
        return [(m[p][0] - m[q][0], m[p][1] - m[q][1]) for p, q in pairs]

    rng = np.random.default_rng(0)
    full = np.array(margins(np.arange(len(y))))
    draws = np.array([margins(rng.integers(0, len(y), len(y))) for _ in range(n)])
    out = {}
    for k, (p, q) in enumerate(pairs):
        stats = {'no_overlap': (full[k, 0], draws[:, k, 0]), 'overlap': (full[k, 1], draws[:, k, 1]),
                 'overlap_minus_no_overlap': (full[k, 1] - full[k, 0], draws[:, k, 1] - draws[:, k, 0])}
        out[p + '-' + q] = {s: {'points': v, 'ci95': list(np.percentile(d, [2.5, 97.5]))} for s, (v, d) in stats.items()}
        print('  %-20s' % (p + ' - ' + q), '  '.join('%s %+.2f [%+.2f, %+.2f]' % (
            s, r['points'], *r['ci95']) for s, r in out[p + '-' + q].items()))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--by', choices=('count', 'peak'), default='count')
    a.add_argument('--n', type=int, default=5000); a.add_argument('--json'); a = a.parse_args()
    ann = pd.read_csv(os.path.join(ROOT, 'data/us8k-poly/annotations.csv'))
    ann['peak'] = ann['events'].map(peak_overlap)
    out = {'composition': composition(ann)} if a.by == 'peak' else {}
    test = ann[ann.split == 'test'].reset_index(drop=True)
    n = test['n_events' if a.by == 'count' else 'peak'].to_numpy()
    for group in ('results_poly', 'results_poly_e60'):
        res, runs = {}, {}
        arms = [x for x in ARMS if all(os.path.exists(os.path.join(RES, group, 'poly_%s_seed%d' % (x, s),
                                                                  'predictions_test.npz')) for s in SEEDS)]
        if len(arms) < len(ARMS):
            print('%s: skipping arms without all seeds: %s' % (group, sorted(set(ARMS) - set(arms))))
        for arm in arms:
            for seed in SEEDS:
                d = os.path.join(RES, group, 'poly_%s_seed%d' % (arm, seed))
                z = np.load(os.path.join(d, 'predictions_test.npz'))
                m = json.load(open(os.path.join(d, 'metrics.json'), encoding='utf-8'))
                assert len(z['y_true']) == len(n)
                y = (z['y_true'] > 0.5).astype(float); runs.setdefault(arm, []).append(z['logits'].astype(np.float64))
                for k in (1, 2, 3, 4, 'all'):
                    s = np.ones(len(n), bool) if k == 'all' else n == k
                    r = multi_label_metrics(z['y_true'][s], z['logits'][s], m['classes'], tune_thresholds=False)
                    res.setdefault(arm, {}).setdefault(str(k), []).append(r['macro_auprc'])
                assert abs(res[arm]['all'][-1] - m['test']['macro_auprc']) < 1e-3, (group, arm, seed)
        out[group] = res
        print('\n==', group, 'by', a.by, '(seed order 42, 1, 2)')
        for k in ('1', '2', '3', '4', 'all'):
            v = {x: np.array(res[x][k]) for x in arms}
            h, c, f = v['hybrid'], v['cnn'], v['hybrid_ffn']
            print(k.rjust(4), '%5d' % (len(n) if k == 'all' else (n == int(k)).sum()),
                  ' '.join('%s %.3f' % (x, v[x].mean()) for x in arms),
                  '| h-c %+.2f [%s]' % (100 * (h - c).mean(), ' '.join('%+.2f' % q for q in 100 * (h - c))),
                  '| h-ffn %+.2f [%s]' % (100 * (h - f).mean(), ' '.join('%+.2f' % q for q in 100 * (h - f))))
        if a.by == 'peak':
            runs.pop('hybrid_noattn')
            out[group + '_bootstrap'] = bootstrap(runs, y, n, a.n)
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
