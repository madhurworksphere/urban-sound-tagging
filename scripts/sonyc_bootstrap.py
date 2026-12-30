"""Paired clip bootstrap of the SONYC-UST differences at 30 and 60 epochs.

Resamples the 664 test clips. At 30 epochs each arm was trained once (seed
42). At 60 epochs every arm has seeds 42, 1 and 2; each resample scores every
seed on the same clips and averages the metric over seeds, so the interval
covers test-clip sampling around the seed mean. Seed variation itself is
tested by the paired t-test over seeds in decomposition.py. The narrow
control (hybrid_ffn512) and the seed runs join when present; an arm missing a
seed is left out of that budget. The ablated arm retrained at its own
selected rate of 1e-3 (seed 42 only) is compared with every arm's seed-42
run, at 30 epochs and in a separate seed-42 budget at 60.

Usage:  python scripts/sonyc_bootstrap.py [--json out.json] [--n 5000]
"""
import argparse, json, os
import numpy as np

ROOT = os.environ.get('G2_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ('hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512')
PAIRS = (('hybrid', 'cnn'), ('hybrid', 'hybrid_ffn'), ('hybrid', 'hybrid_noattn'),
         ('cnn', 'hybrid_ffn'), ('hybrid_ffn', 'hybrid_noattn'),
         ('hybrid', 'hybrid_ffn512'), ('hybrid_ffn512', 'hybrid_noattn'), ('hybrid_ffn', 'hybrid_ffn512'))
BUDGETS = {'30': [('results_sonyc', 42)],
           '60': [('results_sonyc_e60', 42), ('results_sonyc_e60_seeds', 1), ('results_sonyc_e60_seeds', 2)],
           '60_seed42': [('results_sonyc_e60', 42)]}
LR = {'30': 'results_sonyc_lr', '60_seed42': 'results_sonyc_e60_lr'}   # ablated arm at 1e-3, seed 42
LR_ARM = 'hybrid_noattn@1e-3'
PAIRS += ((LR_ARM, 'hybrid_noattn'), ('hybrid', LR_ARM), ('cnn', LR_ARM),
          ('hybrid_ffn', LR_ARM), ('hybrid_ffn512', LR_ARM))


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


def load(group, arm, seed, y):
    d = os.path.join(ROOT, group, 'sonyc_%s_seed%d' % (arm, seed))
    if not os.path.exists(os.path.join(d, 'predictions_test.npz')):
        return None, y
    f = np.load(os.path.join(d, 'predictions_test.npz'))
    yt = (f['y_true'] > 0.5).astype(float)
    assert y is None or np.array_equal(y, yt); y = yt
    z = 1 / (1 + np.exp(-f['logits'].astype(np.float64)))
    t = json.load(open(os.path.join(d, 'metrics.json'), encoding='utf-8'))['test']
    mi, ma = scores(y, z)
    assert abs(mi - t['micro_auprc']) < 2e-3 and abs(ma - t['macro_auprc']) < 2e-3, (d, mi, ma, t['micro_auprc'], t['macro_auprc'])
    return z, y


def main():
    a = argparse.ArgumentParser(); a.add_argument('--json'); a.add_argument('--n', type=int, default=5000); a = a.parse_args()
    out = {}
    for budget, runs in BUDGETS.items():
        z, y = {}, None
        for arm in ARMS:
            zs = []
            for group, seed in runs:
                zz, y = load(group, arm, seed, y)
                zs.append(zz)
            if any(zz is None for zz in zs):
                print('%s epochs: %s has %d of %d seeds, left out' % (budget, arm, sum(zz is not None for zz in zs), len(runs)))
                continue
            z[arm] = zs
        if budget in LR:
            zz, y = load(LR[budget], 'hybrid_noattn', 42, y)
            if zz is not None:
                z[LR_ARM] = [zz]
            elif budget not in ('30', '60'):
                print('%s epochs: no ablated run at 1e-3 yet, budget skipped' % budget)
                continue
        arms = list(z)
        if not arms:
            print('%s epochs: no arm has every seed yet' % budget)
            continue
        def mean_scores(idx, arm):
            return np.mean([scores(y[idx], zz[idx]) for zz in z[arm]], axis=0)
        rng = np.random.default_rng(0); B = {x: np.empty((a.n, 2)) for x in arms}
        for b in range(a.n):
            i = rng.integers(0, len(y), len(y))
            for x in arms:
                B[x][b] = mean_scores(i, x)
        allc = np.arange(len(y))
        full = {x: mean_scores(allc, x) for x in arms}
        print('\n== %s epochs, %d seed(s), clips %d' % (budget, len(runs), len(y))); out[budget] = {}
        for x in arms:
            print('  %-15s micro %.4f  macro %.4f' % (x, full[x][0], full[x][1]))
        for p, q in PAIRS:
            if p not in z or q not in z:
                continue
            d = 100 * (full[p] - full[q])
            ci = np.percentile(100 * (B[p] - B[q]), [2.5, 97.5], axis=0)
            print('%-30s micro %+.2f [%+.2f, %+.2f]   macro %+.2f [%+.2f, %+.2f]' % (
                p + ' - ' + q, d[0], ci[0, 0], ci[1, 0], d[1], ci[0, 1], ci[1, 1]))
            out[budget][p + '-' + q] = dict(micro=d[0], micro_ci=list(ci[:, 0]), macro=d[1], macro_ci=list(ci[:, 1]),
                                            seeds=len(runs))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
