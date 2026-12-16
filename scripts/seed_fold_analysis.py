"""Fold x seed analysis for the reviewer's request of three seeds per fold.

Every arm is trained with seeds 42, 1 and 2 on every fold. The seeds change
the initialisation and data order, not the fold partition, so the three runs
of one fold are repeated measurements of the same split rather than new
splits. The analysis therefore:

1. splits each arm's variance into a between-fold component and a
   within-fold (seed) component, by one-way random-effects ANOVA with folds
   as groups;
2. tests each pair of arms on the per-fold seed means, with the corrected
   resampled t-test of Nadeau & Bengio (2003) at k = number of folds, and
   Holm (1979) within the family. Averaging the seeds first removes most of
   the seed noise from each fold's difference, but does not add independent
   folds, so the fold-dependence correction is unchanged;
3. reports the same tests on seed 42 alone, as published, for comparison.

Two families are tested when the data exist: every arm at the shared rate
(3e-4), and every arm at the rate selected for it on UrbanSound8K validation,
which moves the ablated arm to 1e-3 (results_esc50_lr).

Usage:  python scripts/seed_fold_analysis.py {esc50|esc50_e60|us8k} [--json out.json]
"""
import argparse, glob, itertools, json, os, re, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ['hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn']
DESIGN = {   # result groups, folds, n_test/n_train (see fold_corrected_tests.py)
    'esc50': dict(groups=['results_esc50', 'results_esc50_seeds'], folds=range(1, 6), ratio=0.3333,
                  extra={'hybrid_noattn@1e-3': ('results_esc50_lr', 'hybrid_noattn')},
                  selected={'hybrid_noattn': 'hybrid_noattn@1e-3'}, primary='hybrid'),
    'esc50_e60': dict(groups=['results_esc50_e60'], folds=range(1, 6), ratio=0.3333,
                      extra={'hybrid_noattn@1e-3': ('results_esc50_e60_lr', 'hybrid_noattn')},
                      selected={'hybrid_noattn': 'hybrid_noattn@1e-3'}, primary='hybrid'),   # 60-epoch budget, every arm at 3e-4 (comment 6)
    'us8k': dict(groups=['results_5fold', 'results_5fold_seeds'], folds=range(1, 11), ratio=0.1251,
                 extra={}, primary=None),
}
# primary family as in fold_corrected_tests.py: ESC-50 tests the hybrid against
# each other arm (3 tests); UrbanSound8K tests all six pairs. Holm is reported
# for the primary family and for all six pairs.
SEEDS = [42, 1, 2]
NAME = re.compile(r'^(?:us8k|esc50)_(.+?)_seed(\d+)_fold(\d+)$')


def load(groups, metric='macro_f1'):
    d = {}
    for g in groups:
        for p in glob.glob(os.path.join(ROOT, g, '*', 'metrics.json')):
            m = NAME.match(os.path.basename(os.path.dirname(p)))
            if m:
                d.setdefault(m.group(1), {})[(int(m.group(2)), int(m.group(3)))] = \
                    json.load(open(p))['test'][metric]
    return d


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def corrected_t(diff, ratio):
    k = len(diff); mu = diff.mean(); var = diff.var(ddof=1)
    p_naive = 2 * stats.t.sf(abs(mu / np.sqrt(var / k)), k - 1)
    p_corr = 2 * stats.t.sf(abs(mu / np.sqrt((1 / k + ratio) * var)), k - 1)
    return mu, np.sqrt(var), p_naive, p_corr


def mde_points(sd, k, ratio, power=0.8):
    """Smallest mean difference (points) detectable at 80% power, corrected test."""
    tc = stats.t.ppf(0.975, k - 1); scale = 1 / k + ratio
    def pw(dz):
        nc = dz / np.sqrt(scale)
        return stats.nct.sf(tc, k - 1, nc) + stats.nct.cdf(-tc, k - 1, nc)
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    return hi * sd


def components(cells, folds, seeds):
    """One-way random effects: folds are groups, seeds are replicates."""
    y = np.array([[cells[(s, f)] for s in seeds] for f in folds])   # folds x seeds
    k, r = y.shape
    ms_between = r * y.mean(1).var(ddof=1)
    ms_within = y.var(1, ddof=1).mean()
    var_fold = max(0.0, (ms_between - ms_within) / r)
    return dict(mean=y.mean(), fold_sd=np.sqrt(var_fold), seed_sd=np.sqrt(ms_within),
                share_fold=var_fold / (var_fold + ms_within), fold_means=y.mean(1),
                seed_range=(y.max(1) - y.min(1)).mean())


def test_pairs(data, pairs, folds, ratio):
    k = len(folds); rows = []
    for x, y in pairs:
        d3 = np.array([np.mean([data[x][(s, f)] for s in SEEDS]) - np.mean([data[y][(s, f)] for s in SEEDS])
                       for f in folds])
        d1 = np.array([data[x][(42, f)] - data[y][(42, f)] for f in folds])
        mu, sd, pn, pc = corrected_t(d3, ratio)
        mu1, sd1, pn1, pc1 = corrected_t(d1, ratio)
        wil = stats.wilcoxon(d3).pvalue if np.any(d3 != 0) else 1.0
        rows.append(dict(pair='%s - %s' % (x, y), diff=100 * mu, sd=100 * sd, d_z=mu / sd, p_naive=pn,
                         p_corr=pc, wilcoxon=wil, mde=100 * mde_points(sd, k, ratio),
                         diff_seed42=100 * mu1, sd_seed42=100 * sd1, p_corr_seed42=pc1,
                         mde_seed42=100 * mde_points(sd1, k, ratio), folds_positive=int((d3 > 0).sum())))
    return rows


def family(name, arms, data, folds, ratio, primary):
    """All six pairs of `arms`; Holm over the primary family and over all six."""
    rows = test_pairs(data, list(itertools.combinations(arms, 2)), folds, ratio)
    for r, h, h1 in zip(rows, holm([r['p_corr'] for r in rows]), holm([r['p_corr_seed42'] for r in rows])):
        r['holm_all6'] = h; r['holm_all6_seed42'] = h1
    prim = [r for r in rows if primary is None or r['pair'].startswith(primary + ' - ')]
    for r, h, h1 in zip(prim, holm([r['p_corr'] for r in prim]), holm([r['p_corr_seed42'] for r in prim])):
        r['holm_corr'] = h; r['holm_corr_seed42'] = h1
    k = len(folds)
    print('\n== %s: %s' % (name, ', '.join(arms)))
    print('Paired on per-fold seed means (k=%d, n_test/n_train=%.4f); seed 42 alone for comparison' % (k, ratio))
    print('holm_c: Holm over the primary family (%s); holm_6: over all six pairs' % (
        'hybrid vs each other arm' if primary else 'all six pairs'))
    print('%-34s %7s %6s %5s %8s %8s %8s %8s %6s %5s | %7s %6s %8s %8s' % (
        'pair', 'diff', 'sd', 'd_z', 'p_naive', 'p_corr', 'holm_c', 'holm_6', 'MDE', '+fold',
        's42diff', 's42sd', 's42p_c', 's42holm'))
    f4 = lambda r, key: ('%.4f' % r[key]) if key in r else '   -'
    for r in rows:
        print('%-34s %+7.2f %6.2f %5.2f %8.4f %8.4f %8s %8s %6.2f %3d/%d | %+7.2f %6.2f %8.4f %8s' % (
            r['pair'], r['diff'], r['sd'], r['d_z'], r['p_naive'], r['p_corr'], f4(r, 'holm_corr'),
            f4(r, 'holm_all6'), r['mde'], r['folds_positive'], k,
            r['diff_seed42'], r['sd_seed42'], r['p_corr_seed42'], f4(r, 'holm_corr_seed42')))
    fm = {x: [np.mean([data[x][(s, f)] for s in SEEDS]) for f in folds] for x in arms}
    print('Per-fold seed means:')
    for i, f in enumerate(folds):
        m = {x: fm[x][i] for x in arms}
        print('  fold %2d ' % f + ' '.join('%s=%.4f' % kv for kv in m.items()), '| first:', max(m, key=m.get))
    cells = [(s, f) for s in SEEDS for f in folds]
    first = {x: sum(max(arms, key=lambda a: data[a][c]) == x for c in cells) for x in arms}
    fold_mean = [np.mean([fm[x][i] for x in arms]) for i in range(k)]
    arm_mean = {x: np.mean(fm[x]) for x in arms}
    summary = dict(first_in_runs=first, n_runs=len(cells),
                   fold_spread=100 * (max(fold_mean) - min(fold_mean)),
                   arch_spread=100 * (max(arm_mean.values()) - min(arm_mean.values())),
                   arm_means=arm_mean)
    print('first in individual runs:', first, 'of', len(cells),
          '| fold spread %.2f pts, architectural spread %.2f pts' % (summary['fold_spread'], summary['arch_spread']))
    return dict(arms=arms, pairs=rows, summary=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=sorted(DESIGN))
    ap.add_argument('--json')
    a = ap.parse_args()
    D = DESIGN[a.dataset]; folds = list(D['folds'])
    data = load(D['groups'])
    for label, (g, arm) in D['extra'].items():
        got = load([g]).get(arm)
        if got:
            data[label] = got
    arms = [x for x in ARMS + list(D['extra']) if x in data]
    complete = [x for x in arms if all((s, f) in data[x] for s in SEEDS for f in folds)]
    print('coverage:', {x: len(data[x]) for x in arms}, '| complete fold x seed grid:', complete)
    if not complete:
        return 1
    out = {'dataset': a.dataset, 'arms': {}, 'families': {}}

    print('\n%-20s %7s %8s %8s %10s %10s' % ('arm', 'mean', 'fold sd', 'seed sd', 'fold share', 'seed range'))
    for x in complete:
        c = components(data[x], folds, SEEDS)
        out['arms'][x] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in c.items()}
        print('%-20s %7.4f %8.4f %8.4f %9.1f%% %10.4f' % (x, c['mean'], c['fold_sd'], c['seed_sd'],
                                                       100 * c['share_fold'], c['seed_range']))

    shared = [x for x in ARMS if x in complete]
    if len(shared) == 4:
        out['families']['shared_rate'] = family('every arm at the shared rate', shared, data, folds,
                                                D['ratio'], D['primary'])
    sel = [D.get('selected', {}).get(x, x) for x in ARMS]
    if D.get('selected') and all(x in complete for x in sel):
        out['families']['selected_rate'] = family('every arm at its selected rate', sel, data, folds,
                                                  D['ratio'], D['primary'])
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    sys.exit(main())
