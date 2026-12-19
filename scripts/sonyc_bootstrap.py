"""Paired clip bootstrap of the SONYC-UST differences at 30 and 60 epochs.

Resamples the 664 test clips. It covers the sampling of test clips only, not
training (seed) variation, because each arm was trained once.

Usage:  python scripts/sonyc_bootstrap.py [--json out.json] [--n 5000]
"""
import argparse, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ('hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn')
PAIRS = (('hybrid', 'cnn'), ('hybrid', 'hybrid_ffn'), ('hybrid', 'hybrid_noattn'),
         ('cnn', 'hybrid_ffn'), ('hybrid_ffn', 'hybrid_noattn'))


def ap(y, s):
    """Average precision with tied scores grouped, as in scikit-learn."""
    o = np.argsort(-s, kind='mergesort'); y, s = y[o], s[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    if tp[-1] == 0:
        return np.nan
    return float(np.sum(np.diff(np.r_[0, tp]) / tp[-1] * tp / (last + 1)))


def scores(y, z):
    return ap(y.ravel(), z.ravel()), np.nanmean([ap(y[:, c], z[:, c]) for c in range(y.shape[1])])


def main():
    a = argparse.ArgumentParser(); a.add_argument('--json'); a.add_argument('--n', type=int, default=5000); a = a.parse_args()
    out = {}
    for group in ('results_sonyc', 'results_sonyc_e60'):
        z, y = {}, None
        for arm in ARMS:
            d = os.path.join(ROOT, group, 'sonyc_%s_seed42' % arm)
            f = np.load(os.path.join(d, 'predictions_test.npz'))
            yt = (f['y_true'] > 0.5).astype(float)
            assert y is None or np.array_equal(y, yt); y = yt
            z[arm] = 1 / (1 + np.exp(-f['logits'].astype(np.float64)))
            t = json.load(open(os.path.join(d, 'metrics.json'), encoding='utf-8'))['test']
            mi, ma = scores(y, z[arm])
            assert abs(mi - t['micro_auprc']) < 2e-3 and abs(ma - t['macro_auprc']) < 2e-3, (group, arm, mi, ma, t['micro_auprc'], t['macro_auprc'])
        rng = np.random.default_rng(0); B = {x: np.empty((a.n, 2)) for x in ARMS}
        for b in range(a.n):
            i = rng.integers(0, len(y), len(y))
            for x in ARMS:
                B[x][b] = scores(y[i], z[x][i])
        print('\n==', group, 'clips', len(y)); out[group] = {}
        for p, q in PAIRS:
            full = 100 * (np.array(scores(y, z[p])) - scores(y, z[q]))
            ci = np.percentile(100 * (B[p] - B[q]), [2.5, 97.5], axis=0)
            print('%-28s micro %+.2f [%+.2f, %+.2f]   macro %+.2f [%+.2f, %+.2f]' % (
                p + ' - ' + q, full[0], ci[0, 0], ci[1, 0], full[1], ci[0, 1], ci[1, 1]))
            out[group][p + '-' + q] = dict(micro=full[0], micro_ci=list(ci[:, 0]), macro=full[1], macro_ci=list(ci[:, 1]))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
