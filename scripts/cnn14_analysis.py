"""Frozen CNN14 probe (reviewer comment 8) against the AST probe and the
from-scratch arms, the narrow control included, on UrbanSound8K folds 1-5:
per-class F1 on predictions pooled over the five folds, fold-difficulty
correlations, CIs and Holm over the five from-scratch arms. Writes
results_cnn14/cnn14_analysis.json."""
import json, numpy as np
from scipy import stats
from sklearn.metrics import f1_score
F = range(1, 6); R = 0.1338
SRC = {'cnn14': ('results_cnn14', 'cnn14frozen_cnn14_frozen'), 'ast': ('results_ast', 'astfrozen_ast_frozen'),
       'hybrid': ('results_5fold', 'us8k_hybrid'), 'cnn': ('results_5fold', 'us8k_cnn'),
       'hybrid_ffn': ('results_5fold', 'us8k_hybrid_ffn'), 'hybrid_noattn': ('results_5fold', 'us8k_hybrid_noattn'),
       'hybrid_ffn512': ('results_5fold', 'us8k_hybrid_ffn512')}
SCRATCH = ('hybrid', 'hybrid_ffn', 'cnn', 'hybrid_noattn', 'hybrid_ffn512')
m = lambda k, f: json.load(open('%s/%s_seed42_fold%d/metrics.json' % (SRC[k][0], SRC[k][1], f)))
def pooled(k):
    y, p = [], []
    for f in F:
        z = np.load('%s/%s_seed42_fold%d/predictions_test.npz' % (SRC[k][0], SRC[k][1], f))
        y.append(z['y_true']); p.append(z['logits'].argmax(1))
    return np.concatenate(y), np.concatenate(p)
classes = list(m('cnn14', 1)['test']['per_class'])
pc = {}
for k in ('cnn14', 'ast', 'hybrid'):
    y, p = pooled(k); pc[k] = f1_score(y, p, average=None, labels=range(len(classes)))
out = {'per_class': {c: {k: round(float(pc[k][i]), 4) for k in pc} for i, c in enumerate(classes)}}
for k in ('cnn14', 'ast'):
    gain = 100 * (pc[k] - pc['hybrid'])
    out['r_hybridF1_gain_' + k] = round(float(np.corrcoef(pc['hybrid'], gain)[0, 1]), 3)
mf = {k: np.array([m(k, f)['test']['macro_f1'] for f in F]) for k in SRC}
scratch = np.mean([mf[k] for k in SCRATCH], 0)
out['per_fold'] = {k: [round(float(v), 4) for v in mf[k]] for k in mf}
out['r_fold_scratch_' + 'cnn14'] = round(float(np.corrcoef(scratch, mf['cnn14'])[0, 1]), 3)
out['r_fold_scratch_ast'] = round(float(np.corrcoef(scratch, mf['ast'])[0, 1]), 3)
out['cnn14_gain_over_scratch_per_fold'] = [round(float(x), 2) for x in 100 * (mf['cnn14'] - scratch)]
out['cnn14_mean'] = round(float(mf['cnn14'].mean()), 4); out['cnn14_fold_sd'] = round(float(mf['cnn14'].std(ddof=1)), 4)
out['cnn14_accuracy'] = round(float(np.mean([m('cnn14', f)['test']['accuracy'] for f in F])), 4)
cost = m('cnn14', 1)['cost']; out['cnn14_params_m'] = round(cost['params_m'], 2); out['cnn14_gmacs'] = round(cost['gmacs'], 2)
rows = {}
for b in ('ast',) + SCRATCH:
    d = 100 * (mf['cnn14'] - mf[b]); k = len(d); se = d.std(ddof=1) / np.sqrt(k); tq = stats.t.ppf(.975, k - 1)
    tc = d.mean() / (d.std(ddof=1) * np.sqrt(1 / k + R))
    rows[b] = dict(base_mean=round(float(mf[b].mean()), 4), diff=round(float(d.mean()), 2),
                   ci=[round(float(d.mean() - tq * se), 2), round(float(d.mean() + tq * se), 2)],
                   p_naive=round(float(stats.ttest_rel(mf['cnn14'], mf[b]).pvalue), 4),
                   p_corr=round(float(2 * stats.t.sf(abs(tc), k - 1)), 4), dz=round(float(d.mean() / d.std(ddof=1)), 2),
                   folds_ahead=int((d > 0).sum()))
ps = [rows[b]['p_corr'] for b in SCRATCH]
order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for i, j in enumerate(order): run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1, run)
for b, a in zip(SCRATCH, adj): rows[b]['holm_corr'] = round(float(a), 4)
out['vs'] = rows
json.dump(out, open('results_cnn14/cnn14_analysis.json', 'w'), indent=1); print(json.dumps(out, indent=1))
