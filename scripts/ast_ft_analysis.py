"""Full fine-tune of the native-input AST (reviewer comment 8) against the frozen
native-input probe, the CNN14 probe and the from-scratch arms on UrbanSound8K
folds 1-5. Corrected resampled t-tests (ratio 0.1338); Holm over the five
from-scratch arms, the narrow control included; Pitman-Morgan tests of equal fold variance. Per-class F1 on predictions pooled over the folds.
Writes results_ast_ft/ast_ft_analysis.json."""
import json, numpy as np
from scipy import stats
from sklearn.metrics import f1_score
F = range(1, 6); R = 0.1338
SRC = {'ft': ('results_ast_ft', 'astftnative_ast_native'),
       'native': ('results_ast_native', 'astfrozennative_ast_frozen_native'),
       'ast': ('results_ast', 'astfrozen_ast_frozen'),
       'cnn14': ('results_cnn14', 'cnn14frozen_cnn14_frozen'),
       'hybrid_ffn': ('results_5fold', 'us8k_hybrid_ffn'), 'hybrid': ('results_5fold', 'us8k_hybrid'),
       'cnn': ('results_5fold', 'us8k_cnn'), 'hybrid_noattn': ('results_5fold', 'us8k_hybrid_noattn'),
       'hybrid_ffn512': ('results_5fold', 'us8k_hybrid_ffn512')}
SCRATCH = ('hybrid_ffn', 'hybrid', 'cnn', 'hybrid_noattn', 'hybrid_ffn512')
d_ = lambda k, f: '%s/%s_seed42_fold%d/' % (*SRC[k], f)
M = {k: [json.load(open(d_(k, f) + 'metrics.json')) for f in F] for k in SRC}
mf = {k: np.array([x['test']['macro_f1'] for x in M[k]]) for k in SRC}
ys = {}; pc = {}
for k in ('ft', 'native', 'cnn14', 'hybrid'):
    z = [np.load(d_(k, f) + 'predictions_test.npz') for f in F]
    ys[k] = np.concatenate([a['y_true'] for a in z])
    pc[k] = f1_score(ys[k], np.concatenate([a['logits'].argmax(1) for a in z]), average=None)
assert all(np.array_equal(ys['ft'], v) for v in ys.values()), 'test clips differ between arms'
classes = list(M['ft'][0]['test']['per_class'])
def row(a, b):
    d = 100 * (mf[a] - mf[b]); k = len(d); sd = d.std(ddof=1); se = sd / k ** .5; tq = stats.t.ppf(.975, k - 1)
    return dict(diff=round(d.mean(), 2), ci=[round(d.mean() - tq * se, 2), round(d.mean() + tq * se, 2)],
                p_naive=round(float(stats.ttest_rel(mf[a], mf[b]).pvalue), 5),
                p_corr=round(float(2 * stats.t.sf(abs(d.mean() / (sd * (1 / k + R) ** .5)), k - 1)), 5),
                dz=round(d.mean() / sd, 2), folds_ahead=int((d > 0).sum()), per_fold=[round(x, 2) for x in d.tolist()])
rows = {b: row('ft', b) for b in SRC if b != 'ft'}
run = 0
for i, b in enumerate(sorted(SCRATCH, key=lambda b: rows[b]['p_corr'])):
    run = max(run, (len(SCRATCH) - i) * rows[b]['p_corr']); rows[b]['holm_corr'] = round(min(1, run), 4)
scratch = np.mean([mf[k] for k in SCRATCH], 0)
out = dict(per_fold={k: [round(v, 4) for v in mf[k].tolist()] for k in mf},
           mean={k: round(float(v.mean()), 4) for k, v in mf.items()},
           fold_sd={k: round(float(v.std(ddof=1)), 4) for k, v in mf.items()},
           accuracy_ft=round(float(np.mean([x['test']['accuracy'] for x in M['ft']])), 4),
           best_epoch={k: [x.get('best_epoch') for x in M[k]] for k in ('ft', 'native')},
           cost_ft=M['ft'][0]['cost'], cost_native=M['native'][0]['cost'], vs=rows,
           # Pitman-Morgan: equal fold variance of two paired samples <=> corr(x + y, x - y) = 0
           pitman_morgan_p={k: {a: round(float(stats.pearsonr(mf[k] + mf[a], mf[k] - mf[a])[1]), 3) for a in SCRATCH}
                            for k in ('ast', 'native', 'cnn14', 'ft')},
           r_fold_scratch_ft=round(float(np.corrcoef(scratch, mf['ft'])[0, 1]), 3),
           per_class={c: {k: round(float(pc[k][i]), 4) for k in pc} for i, c in enumerate(classes)})
json.dump(out, open('results_ast_ft/ast_ft_analysis.json', 'w'), indent=1); print(json.dumps(out))
