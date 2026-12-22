"""How often a test clip shares its source recording with the training data.

UrbanSound8K's 8732 clips are cut from 1297 recordings (the fsID column), so a
random split puts excerpts of one recording on both sides. This measures the
share of test clips affected, under the official folds as used here (one test
fold, the next fold for validation, eight for training) and under random splits.
It also lists the recordings that cross official folds, and any recording that
feeds more than one US8K-Poly split.

Usage:  python scripts/split_leakage.py [--n 1000] [--json out.json]
"""
import argparse, ast, json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def shared(rec, test, train):
    """Percentage of test clips whose recording also occurs in training."""
    return 100 * np.isin(rec[test], np.unique(rec[train])).mean()


def main():
    a = argparse.ArgumentParser(); a.add_argument('--n', type=int, default=1000); a.add_argument('--json'); a = a.parse_args()
    m = pd.read_csv(os.path.join(ROOT, 'data/UrbanSound8K/metadata/UrbanSound8K.csv'))
    rec, fold, n = m['fsID'].to_numpy(), m['fold'].to_numpy(), len(m)
    out = {'clips': n, 'recordings': int(m['fsID'].nunique())}

    test_folds = [(rec, fold == k, ~np.isin(fold, (k, k % 10 + 1))) for k in range(1, 11)]
    out['official_folds_percent'] = 100 * sum(np.isin(r[t], r[s]).sum() for r, t, s in test_folds) / n
    out['official_folds_same_label_percent'] = 100 * sum(
        np.isin((m['fsID'].astype(str) + m['class']).to_numpy()[t], (m['fsID'].astype(str) + m['class']).to_numpy()[s]).sum()
        for _, t, s in test_folds) / n

    rng = np.random.default_rng(0)
    for name, share in (('random_80_20_percent', 0.2), ('random_10_fold_percent', 0.1)):
        k, v = round(share * n), []
        for _ in range(a.n):
            p = rng.permutation(n); v.append(shared(rec, p[:k], p[k:]))
        out[name] = {'mean': np.mean(v), 'min': np.min(v), 'max': np.max(v), 'draws': a.n}

    g = m.groupby('fsID').agg(folds=('fold', 'nunique'), clips=('fold', 'size'))
    cross = g[g.folds > 1].index
    out['recordings_crossing_folds'] = {
        str(r): {'%s, fold %d' % k: int(c) for k, c in m[m.fsID == r].groupby(['class', 'fold']).size().items()} for r in cross}
    out['clips_from_recordings_crossing_folds'] = int(g.loc[cross, 'clips'].sum())

    ann = pd.read_csv(os.path.join(ROOT, 'data/us8k-poly/annotations.csv'))
    of = m.set_index('slice_file_name')['fsID']
    used = {s: {int(of[e['source']]) for x in d['events'] for e in ast.literal_eval(x)} for s, d in ann.groupby('split')}
    out['us8k_poly_recordings_in_two_splits'] = {
        '%s and %s' % (p, q): sorted(used[p] & used[q]) for p, q in (('train', 'validate'), ('train', 'test'), ('validate', 'test'))}

    print(json.dumps(out, indent=1, default=float))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
