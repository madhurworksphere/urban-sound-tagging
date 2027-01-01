"""Fold-dependence-corrected significance tests for the manuscript.

Cross-validation folds share training data, so the plain paired t-test on
fold-level scores is anti-conservative. This recomputes every architecture
comparison with the corrected resampled t-test of Nadeau & Bengio (2003),
which replaces var(d)/k with (1/k + n_test/n_train) * var(d), and applies
Holm (1979) within each family. It also reports the sensitivity analysis used
in place of post-hoc power: the minimum detectable effect (MDE, in points) at
80% power, uncorrected and corrected.

n_test/n_train is the mean over test folds of (clips in test fold) /
(clips in training folds), with one further fold held out for validation:
0.1251 for UrbanSound8K (all ten folds), 0.1338 for UrbanSound8K folds 1-5,
0.3333 for ESC-50. Recompute them from the metadata if the split changes.

Each comparison also gives the uncorrected 95% confidence interval on the
paired difference and the Bayesian correlated t-test (Corani & Benavoli 2015)
with a region of practical equivalence of +-1 point, as in
seed_fold_analysis.py: the posterior of the mean difference is Student t with
k-1 degrees of freedom, location mean(d) and scale sd(d) * sqrt(1/k + ratio).

Usage:  python scripts/fold_corrected_tests.py [repo_root]
"""
import json, glob, os, re, itertools, sys
import numpy as np
from scipy import stats
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(group, metric='macro_f1'):
    d = {}
    for p in glob.glob(os.path.join(ROOT, group, '*', 'metrics.json')):
        n = os.path.basename(os.path.dirname(p))
        m = re.match(r'^(?:us8k|esc50|astfrozen|astfrozennative|cnn14frozen|astftnative)_(.+?)_seed42_fold(\d+)$', n)
        if not m: continue
        d.setdefault(m.group(1), {})[int(m.group(2))] = json.load(open(p))['test'][metric]
    return d

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj

def nb(diff, ratio):
    k = len(diff); mu = diff.mean(); var = diff.var(ddof=1)
    t_naive = mu / np.sqrt(var / k)
    t_corr = mu / np.sqrt((1 / k + ratio) * var)
    p_n = 2 * stats.t.sf(abs(t_naive), k - 1); p_c = 2 * stats.t.sf(abs(t_corr), k - 1)
    dz = mu / np.sqrt(var)
    # minimum detectable effect, 80% power, two-sided 0.05, at achieved n (naive and corrected)
    tc = stats.t.ppf(0.975, k - 1)
    ncp = lambda d, scale: d / np.sqrt(scale)
    def power(d, scale):
        nc = d / np.sqrt(scale)
        return stats.nct.sf(tc, k - 1, nc) + stats.nct.cdf(-tc, k - 1, nc)
    def mde(scale):
        lo, hi = 0.0, 50.0
        for _ in range(80):
            mid = (lo + hi) / 2
            (lo, hi) = (mid, hi) if power(mid, scale) < 0.8 else (lo, mid)
        return hi
    mde_n = mde(1 / k) ; mde_c = mde(1 / k + ratio)
    half = tc * np.sqrt(var / k)                      # uncorrected 95% CI, as in the tables
    post = stats.t(k - 1, loc=mu, scale=np.sqrt(var * (1 / k + ratio)))
    rope = 0.01                                       # +-1 macro-F1 point
    return dict(k=k, mean=mu * 100, sd=np.sqrt(var) * 100, dz=dz, p_naive=p_n, p_corr=p_c,
                mde_dz_naive=mde_n, mde_dz_corr=mde_c,
                mde_pts_naive=mde_n * np.sqrt(var) * 100, mde_pts_corr=mde_c * np.sqrt(var) * 100,
                ci95=(100 * (mu - half), 100 * (mu + half)), positive=int((diff > 0).sum()),
                p_gt=post.sf(rope), p_eq=post.cdf(rope) - post.cdf(-rope), p_lt=post.cdf(-rope))

def family(title, pairs, data, folds, ratio):
    print('\n== %s  (k=%d folds, n_test/n_train=%.4f, variance factor %.3f)' % (title, len(folds), ratio, (1/len(folds)+ratio)/(1/len(folds))))
    rows = []
    for a, b in pairs:
        diff = np.array([data[a][f] - data[b][f] for f in folds])
        r = nb(diff, ratio); r['pair'] = '%s - %s' % (a, b); rows.append(r)
    pn = np.array([r['p_naive'] for r in rows]); pc = np.array([r['p_corr'] for r in rows])
    hn = holm(pn); hc = holm(pc)
    print('%-26s %7s %6s %6s %8s %8s %8s %8s %7s %7s %16s %5s %15s' % ('pair', 'diff', 'sd', 'dz', 'p_naive', 'p_corr', 'holm_n', 'holm_c', 'MDEpts', 'MDEc', '95% CI', '+fold', 'P(>1)/P(|<1|)'))
    for r, a1, a2 in zip(rows, hn, hc):
        print('%-26s %+7.2f %6.2f %6.2f %8.4f %8.4f %8.4f %8.4f %7.2f %7.2f  [%+6.2f, %+6.2f] %2d/%-2d %6.3f / %.3f' % (
            r['pair'], r['mean'], r['sd'], r['dz'], r['p_naive'], r['p_corr'], a1, a2, r['mde_pts_naive'], r['mde_pts_corr'],
            r['ci95'][0], r['ci95'][1], r['positive'], r['k'], r['p_gt'], r['p_eq']))
    return rows, hn, hc

us = load('results_5fold'); es = load('results_esc50'); ast = load('results_ast')
arms = ['hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn']
print('fold coverage:', {k: sorted(v) for k, v in us.items()}, {k: sorted(v) for k, v in es.items()}, {k: sorted(v) for k, v in ast.items()})
out = {}
out['us8k'] = family('UrbanSound8K, all six pairs', list(itertools.combinations(arms, 2)), us, list(range(1, 11)), 0.1251)
out['esc50'] = family('ESC-50, hybrid vs others', [('hybrid', a) for a in arms[1:]], es, list(range(1, 6)), 0.3333)
out['esc50_all6'] = family('ESC-50, all six pairs', list(itertools.combinations(arms, 2)), es, list(range(1, 6)), 0.3333)
# The narrow control (hybrid_ffn512), tested with the other arms when all its
# folds exist: every pair on UrbanSound8K, the hybrid against each arm on ESC-50.
arms5 = arms + ['hybrid_ffn512']
if sorted(us.get('hybrid_ffn512', {})) == list(range(1, 11)):
    out['us8k_all10'] = family('UrbanSound8K, all ten pairs', list(itertools.combinations(arms5, 2)), us, list(range(1, 11)), 0.1251)
if sorted(es.get('hybrid_ffn512', {})) == list(range(1, 6)):
    out['esc50_5'] = family('ESC-50, hybrid vs the other four', [('hybrid', a) for a in arms5[1:]], es, list(range(1, 6)), 0.3333)
# The pretrained references are compared with every from-scratch arm; the narrow
# control joins their families once its UrbanSound8K folds 1-5 exist.
arms_pre = arms5 if all(f in us.get('hybrid_ffn512', {}) for f in range(1, 6)) else arms
both = {**us, 'ast_frozen': ast['ast_frozen']}
out['ast'] = family('AST frozen probe vs arms, US8K folds 1-5', [('ast_frozen', a) for a in arms_pre], both, list(range(1, 6)), 0.1338)
# Pretrained references added for the reviewer: each backbone fed its own 16 kHz
# input, as a frozen probe, plus the full AST fine-tune. Reported when complete.
for group, model, title in [('results_cnn14', 'cnn14_frozen', 'CNN14 frozen probe'),
                            ('results_ast_native', 'ast_frozen_native', 'AST frozen probe, native input'),
                            ('results_ast_ft', 'ast_native', 'AST fine-tuned, native input')]:
    got = load(group).get(model, {})
    if sorted(got) != list(range(1, 6)):
        print('\n%s: folds %s of 1-5 present; skipped' % (title, sorted(got)))
        continue
    both[model] = got
    out[model] = family('%s vs arms, US8K folds 1-5' % title, [(model, a) for a in arms_pre], both, list(range(1, 6)), 0.1338)
    print('  %s mean %.4f sd %.4f' % (model, np.mean([got[f] for f in range(1, 6)]), np.std([got[f] for f in range(1, 6)], ddof=1)))
if all(m in both for m in ('cnn14_frozen', 'ast_frozen_native')):
    out['probes'] = family('Pretrained CNN vs pretrained transformer, frozen probes', [('ast_frozen_native', 'cnn14_frozen'), ('ast_frozen_native', 'ast_frozen')], both, list(range(1, 6)), 0.1338)
# UrbanSound8K at 60 epochs: the four arms of the original fold-1 budget check,
# extended to all ten folds (seed 42), every run trained for its whole schedule.
us60 = load('results_5fold_e60')
got60 = {a: sorted(us60.get(a, {})) for a in arms}
if all(got60[a] == list(range(1, 11)) for a in arms):
    out['us8k_e60'] = family('UrbanSound8K at 60 epochs, all six pairs', list(itertools.combinations(arms, 2)), us60, list(range(1, 11)), 0.1251)
    print('  means at 60 epochs:', ' '.join('%s=%.4f+-%.4f' % (a, np.mean([us60[a][f] for f in range(1, 11)]),
                                                         np.std([us60[a][f] for f in range(1, 11)], ddof=1)) for a in arms))
    print('  first on fold:', ' '.join('%d:%s' % (f, max(arms, key=lambda a: us60[a][f])) for f in range(1, 11)))
    # Does the budget change the comparison? Each arm's own change from 30 to
    # 60 epochs, and for each pair the change in its difference,
    # (A60 - B60) - (A30 - B30), tested fold by fold in the same way.
    both_budgets = {**{a + '@60': us60[a] for a in arms}, **{a + '@30': us[a] for a in arms}}
    out['us8k_budget_change'] = family('UrbanSound8K, each arm 60 against 30 epochs',
                                       [(a + '@60', a + '@30') for a in arms], both_budgets, list(range(1, 11)), 0.1251)
    change = {a: {f: us60[a][f] - us[a][f] for f in range(1, 11)} for a in arms}
    out['us8k_budget_shift'] = family('UrbanSound8K, change of each pair difference from 30 to 60 epochs',
                                      list(itertools.combinations(arms, 2)), change, list(range(1, 11)), 0.1251)
else:
    print('\nUrbanSound8K at 60 epochs: folds present %s; skipped until all ten exist' % got60)
# The pretrained references against the from-scratch arms at 60 epochs, on the
# five folds the references were run on: does their margin survive the longer
# budget for the from-scratch arms?
if all(f in us60.get(a, {}) for a in arms for f in range(1, 6)):
    for model in ('ast_frozen', 'cnn14_frozen', 'ast_frozen_native', 'ast_native'):
        if model in both:
            d60 = {**{a: us60[a] for a in arms}, model: both[model]}
            out[model + '_e60'] = family('%s vs arms at 60 epochs, US8K folds 1-5' % model,
                                         [(model, a) for a in arms], d60, list(range(1, 6)), 0.1338)
# ESC-50 per-fold ordering
print('\nESC-50 per fold:'); 
for f in range(1, 6): print('  fold', f, ' '.join('%s=%.3f' % (a, es[a][f]) for a in arms), ' hybrid first:', max(arms, key=lambda a: es[a][f]) == 'hybrid')
