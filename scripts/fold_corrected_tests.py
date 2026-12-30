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
    return dict(k=k, mean=mu * 100, sd=np.sqrt(var) * 100, dz=dz, p_naive=p_n, p_corr=p_c,
                mde_dz_naive=mde_n, mde_dz_corr=mde_c,
                mde_pts_naive=mde_n * np.sqrt(var) * 100, mde_pts_corr=mde_c * np.sqrt(var) * 100)

def family(title, pairs, data, folds, ratio):
    print('\n== %s  (k=%d folds, n_test/n_train=%.4f, variance factor %.3f)' % (title, len(folds), ratio, (1/len(folds)+ratio)/(1/len(folds))))
    rows = []
    for a, b in pairs:
        diff = np.array([data[a][f] - data[b][f] for f in folds])
        r = nb(diff, ratio); r['pair'] = '%s - %s' % (a, b); rows.append(r)
    pn = np.array([r['p_naive'] for r in rows]); pc = np.array([r['p_corr'] for r in rows])
    hn = holm(pn); hc = holm(pc)
    print('%-26s %7s %6s %6s %8s %8s %8s %8s %7s %7s' % ('pair', 'diff', 'sd', 'dz', 'p_naive', 'p_corr', 'holm_n', 'holm_c', 'MDEpts', 'MDEc'))
    for r, a1, a2 in zip(rows, hn, hc):
        print('%-26s %+7.2f %6.2f %6.2f %8.4f %8.4f %8.4f %8.4f %7.2f %7.2f' % (r['pair'], r['mean'], r['sd'], r['dz'], r['p_naive'], r['p_corr'], a1, a2, r['mde_pts_naive'], r['mde_pts_corr']))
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
# ESC-50 per-fold ordering
print('\nESC-50 per fold:'); 
for f in range(1, 6): print('  fold', f, ' '.join('%s=%.3f' % (a, es[a][f]) for a in arms), ' hybrid first:', max(arms, key=lambda a: es[a][f]) == 'hybrid')
