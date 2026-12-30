"""Frozen AST probe on its native input (16 kHz -> 10 s, AudioSet filterbank
normalisation; reviewer comment 8) against the mismatched-input AST probe, the
frozen CNN14 probe and the from-scratch arms on UrbanSound8K folds 1-5.
Per-class F1 on predictions pooled over the folds, fold-difficulty correlations,
corrected resampled t-tests (ratio 0.1338) and Holm over the five from-scratch
arms, the narrow control included. Writes results_ast_native/ast_native_analysis.json."""
import json, sys, numpy as np
from scipy import stats
from sklearn.metrics import f1_score
F = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else list(range(1, 6))
R = 0.1338
SRC = {'native': ('results_ast_native', 'astfrozennative_ast_frozen_native'),
       'cnn14': ('results_cnn14', 'cnn14frozen_cnn14_frozen'), 'ast': ('results_ast', 'astfrozen_ast_frozen'),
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
classes = list(m('native', F[0])['test']['per_class'])
pc = {}
for k in ('native', 'ast', 'cnn14', 'hybrid'):
    y, p = pooled(k); pc[k] = f1_score(y, p, average=None, labels=range(len(classes)))
out = {'folds': F, 'per_class': {c: {k: round(float(pc[k][i]), 4) for k in pc} for i, c in enumerate(classes)}}
out['per_class_gain_native_over_hybrid'] = {c: round(float(100 * (pc['native'][i] - pc['hybrid'][i])), 1) for i, c in enumerate(classes)}
out['per_class_gain_native_over_ast'] = {c: round(float(100 * (pc['native'][i] - pc['ast'][i])), 1) for i, c in enumerate(classes)}
out['r_hybridF1_gain_native'] = round(float(np.corrcoef(pc['hybrid'], pc['native'] - pc['hybrid'])[0, 1]), 3)
mf = {k: np.array([m(k, f)['test']['macro_f1'] for f in F]) for k in SRC}
scratch = np.mean([mf[k] for k in SCRATCH], 0)
out['per_fold'] = {k: [round(float(v), 4) for v in mf[k]] for k in mf}
out['best_epoch_native'] = [m('native', f)['best_epoch'] for f in F]
out['r_fold_scratch_native'] = round(float(np.corrcoef(scratch, mf['native'])[0, 1]), 3)
out['native_gain_over_scratch_per_fold'] = [round(float(x), 2) for x in 100 * (mf['native'] - scratch)]
out['native_mean'] = round(float(mf['native'].mean()), 4); out['native_fold_sd'] = round(float(mf['native'].std(ddof=1)), 4)
out['native_accuracy'] = round(float(np.mean([m('native', f)['test']['accuracy'] for f in F])), 4)
cost = m('native', F[0])['cost']; out['native_params_m'] = round(cost['params_m'], 2); out['native_gmacs'] = round(cost['gmacs'], 2)
def row(a, b):
    d = 100 * (mf[a] - mf[b]); k = len(d); sd = d.std(ddof=1); se = sd / np.sqrt(k); tq = stats.t.ppf(.975, k - 1)
    tc = d.mean() / (sd * np.sqrt(1 / k + R))
    return dict(a=a, b=b, a_mean=round(float(mf[a].mean()), 4), b_mean=round(float(mf[b].mean()), 4),
                diff=round(float(d.mean()), 2), ci=[round(float(d.mean() - tq * se), 2), round(float(d.mean() + tq * se), 2)],
                p_naive=round(float(stats.ttest_rel(mf[a], mf[b]).pvalue), 4),
                p_corr=round(float(2 * stats.t.sf(abs(tc), k - 1)), 4), dz=round(float(d.mean() / sd), 2),
                folds_ahead=int((d > 0).sum()))
rows = {b: row('native', b) for b in ('ast', 'cnn14') + SCRATCH}
rows['cnn14_minus_native'] = row('cnn14', 'native')
ps = [rows[b]['p_corr'] for b in SCRATCH]
order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for i, j in enumerate(order): run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1, run)
for b, a in zip(SCRATCH, adj): rows[b]['holm_corr'] = round(float(a), 4)
out['vs'] = rows
dst = 'results_ast_native/ast_native_analysis%s.json' % ('' if F == list(range(1, 6)) else '_partial')
json.dump(out, open(dst, 'w'), indent=1); print(json.dumps(out, indent=1))
