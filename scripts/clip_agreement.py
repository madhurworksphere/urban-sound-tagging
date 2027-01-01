"""Which clips do the architectures get wrong? UrbanSound8K, three seeds per fold.

Reads the saved test predictions (predictions_test.npz) of every 30-epoch
UrbanSound8K run -- seed 42 in results_5fold, seeds 1 and 2 in
results_5fold_seeds, each arm at its selected learning rate -- and reports:

1. disagreement: the share of test clips that two runs label differently,
   pooled over the ten folds, for two architectures trained with the same
   seed (all ten pairs of arms, three seeds) and for two seeds of one
   architecture (five arms, three pairs of seeds). The two kinds of pair are
   compared fold by fold with the corrected resampled t-test of Nadeau and
   Bengio (2003) used throughout the paper (n_test/n_train = 0.1251);
2. shared errors: clips both runs get wrong, over the geometric mean of the
   two runs' error counts;
3. output averaging: macro-F1 of the mean of two runs' class probabilities,
   for the same two kinds of pair, compared in the same way.

Each run's saved predictions are first checked against the test macro-F1 in
its metrics.json, and every run of a fold must score the same clips in the
same order.

Usage:  python scripts/clip_agreement.py [--json out.json] [--partial]
        --partial  use the runs that exist (otherwise all 150 are required)
"""
import argparse, itertools, json, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ['hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512']
SEEDS, FOLDS, RATIO = [42, 1, 2], list(range(1, 11)), 0.1251


def run_dir(arm, seed, fold):
    base = 'results_5fold' if seed == 42 else 'results_5fold_seeds'
    return os.path.join(ROOT, base, 'us8k_%s_seed%d_fold%d' % (arm, seed, fold))


def macro_f1(y, p):
    """As sklearn's f1_score(average='macro'): classes present in y or p, 0 when undefined."""
    f = []
    for c in np.union1d(y, p):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def corrected(d):
    """Mean of per-fold differences with the uncorrected and corrected two-sided p."""
    k, mu, sd = len(d), d.mean(), d.std(ddof=1)
    return dict(mean=float(mu), p_naive=float(2 * stats.t.sf(abs(mu / (sd / np.sqrt(k))), k - 1)),
                p_corr=float(2 * stats.t.sf(abs(mu / (sd * np.sqrt(1 / k + RATIO))), k - 1)),
                folds_positive=int((d > 0).sum()))


def load(partial):
    prob, label = {}, {}
    for a, s, f in itertools.product(ARMS, SEEDS, FOLDS):
        d = run_dir(a, s, f); npz = os.path.join(d, 'predictions_test.npz')
        if not os.path.exists(npz):
            if partial:
                continue
            sys.exit('missing %s (use --partial to analyse the runs that exist)' % npz)
        z = np.load(npz, allow_pickle=False)
        rec = json.load(open(os.path.join(d, 'metrics.json')))['test']['macro_f1']
        got = macro_f1(z['y_true'], z['logits'].argmax(1))
        assert abs(got - rec) < 1e-9, ('saved predictions do not reproduce metrics.json', d, got, rec)
        prob[a, s, f] = softmax(z['logits'].astype(np.float64)); label[a, s, f] = z['y_true']
    for f in FOLDS:
        ys = [label[k] for k in label if k[2] == f]
        assert all(np.array_equal(ys[0], y) for y in ys), ('runs of fold %d scored different clips' % f)
    return prob, label


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json'); ap.add_argument('--partial', action='store_true')
    a = ap.parse_args()
    prob, label = load(a.partial)
    complete = [(x, s) for x in ARMS for s in SEEDS if all((x, s, f) in prob for f in FOLDS)]
    pred = {k: v.argmax(1) for k, v in prob.items()}

    def dis(r1, r2, folds=FOLDS):
        return (sum(int(np.sum(pred[(*r1, f)] != pred[(*r2, f)])) for f in folds)
                / sum(len(label[(*r1, f)]) for f in folds))

    def shared(r1, r2):
        e1 = np.concatenate([pred[(*r1, f)] != label[(*r1, f)] for f in FOLDS])
        e2 = np.concatenate([pred[(*r2, f)] != label[(*r2, f)] for f in FOLDS])
        return float(np.sum(e1 & e2) / np.sqrt(np.sum(e1) * np.sum(e2)))

    def averaged(r1, r2):        # per-fold macro-F1 of the averaged class probabilities
        return np.array([macro_f1(label[(*r1, f)], (prob[(*r1, f)] + prob[(*r2, f)]).argmax(1)) for f in FOLDS])

    cross = [((x, s), (y, s)) for s in SEEDS for x, y in itertools.combinations(ARMS, 2)
             if (x, s) in complete and (y, s) in complete]
    within = [((x, s1), (x, s2)) for x in ARMS for s1, s2 in itertools.combinations(SEEDS, 2)
              if (x, s1) in complete and (x, s2) in complete]
    name = lambda p: '%s/%d + %s/%d' % (p[0][0], p[0][1], p[1][0], p[1][1])
    out = dict(complete_runs=['%s/seed%d' % k for k in complete], ratio=RATIO,
               pairs={name(p): dict(kind=kind, disagreement=dis(*p), shared_errors=shared(*p),
                                    averaged_macro_f1=float(averaged(*p).mean()))
                      for kind, ps in (('architecture', cross), ('seed', within)) for p in ps})
    per_fold_cross = np.array([np.mean([dis(*p, folds=[f]) for p in cross]) for f in FOLDS])
    per_fold_within = np.array([np.mean([dis(*p, folds=[f]) for p in within]) for f in FOLDS])
    avg_cross = np.mean([averaged(*p) for p in cross], axis=0)
    avg_within = np.mean([averaged(*p) for p in within], axis=0)
    hc = [p for p in cross if {p[0][0], p[1][0]} == {'hybrid', 'cnn'}]
    hh = [p for p in within if p[0][0] == 'hybrid']
    vals = lambda ps, key: [out['pairs'][name(p)][key] for p in ps]
    out['summary'] = dict(
        n_architecture_pairs=len(cross), n_seed_pairs=len(within),
        disagreement_architecture=float(np.mean(vals(cross, 'disagreement'))),
        disagreement_architecture_range=(min(vals(cross, 'disagreement')), max(vals(cross, 'disagreement'))),
        disagreement_seed=float(np.mean(vals(within, 'disagreement'))),
        disagreement_seed_range=(min(vals(within, 'disagreement')), max(vals(within, 'disagreement'))),
        disagreement_per_fold=dict(architecture=per_fold_cross.tolist(), seed=per_fold_within.tolist()),
        disagreement_test=corrected(per_fold_cross - per_fold_within),
        shared_errors_architecture=float(np.mean(vals(cross, 'shared_errors'))),
        shared_errors_seed=float(np.mean(vals(within, 'shared_errors'))),
        averaged_architecture=float(avg_cross.mean()), averaged_seed=float(avg_within.mean()),
        averaged_test=corrected(avg_cross - avg_within),
        single_runs=float(np.mean([[macro_f1(label[(*r, f)], pred[(*r, f)]) for f in FOLDS] for r in complete])),
        hybrid_cnn=dict(disagreement=float(np.mean(vals(hc, 'disagreement'))),
                        averaged_macro_f1=float(np.mean(vals(hc, 'averaged_macro_f1')))),
        hybrid_seeds=dict(disagreement=float(np.mean(vals(hh, 'disagreement'))),
                          averaged_macro_f1=float(np.mean(vals(hh, 'averaged_macro_f1')))))
    m = out['summary']
    print('runs: %d complete arm/seed sets of %d' % (len(complete), len(ARMS) * len(SEEDS)))
    print('disagreement, different architecture, same seed: %.1f%% (%.1f-%.1f, %d pairs)' % (
        100 * m['disagreement_architecture'], *[100 * v for v in m['disagreement_architecture_range']], len(cross)))
    print('disagreement, same architecture, different seed: %.1f%% (%.1f-%.1f, %d pairs)' % (
        100 * m['disagreement_seed'], *[100 * v for v in m['disagreement_seed_range']], len(within)))
    t = m['disagreement_test']
    print('  architecture minus seed, per fold: %+.2f points, higher on %d/10 folds, p = %.4f, corrected p = %.4f' % (
        100 * t['mean'], t['folds_positive'], t['p_naive'], t['p_corr']))
    print('shared errors: architecture pairs %.3f, seed pairs %.3f' % (m['shared_errors_architecture'], m['shared_errors_seed']))
    t = m['averaged_test']
    print('averaged outputs, macro-F1: architecture pairs %.4f, seed pairs %.4f (single runs %.4f); '
          'difference %+.2f points, corrected p = %.4f' % (m['averaged_architecture'], m['averaged_seed'],
                                                          m['single_runs'], 100 * t['mean'], t['p_corr']))
    print('hybrid + cnn: disagreement %.1f%%, averaged %.4f | two hybrid seeds: disagreement %.1f%%, averaged %.4f' % (
        100 * m['hybrid_cnn']['disagreement'], m['hybrid_cnn']['averaged_macro_f1'],
        100 * m['hybrid_seeds']['disagreement'], m['hybrid_seeds']['averaged_macro_f1']))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
        print('wrote', a.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
