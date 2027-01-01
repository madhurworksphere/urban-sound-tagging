"""ESC-50 with every arm at a learning rate tuned on ESC-50 itself.

The main comparisons use the rates selected on UrbanSound8K (3e-4 for every
arm but the ablated one, which uses 1e-3). This checks whether the ESC-50
ordering survives when each arm is tuned on ESC-50 instead:

1. Selection. Every arm was trained at 1e-4, 3e-4, 1e-3 and 3e-3 on all five
   folds (seed 42, 30 epochs, whole schedule). For each arm the rate with the
   highest mean validation macro-F1 over the five folds is selected; test
   scores play no part. In each fold one fold tests, the next validates and
   the other three train.
2. Comparison. Each arm at its selected rate, three seeds per fold, at the
   30- and the 60-epoch budget, tested as in seed_fold_analysis.py: pairs on
   per-fold seed means with the corrected resampled t-test (k = 5 folds,
   n_test/n_train = 1/3), Holm over the hybrid against each other arm, the
   Bayesian correlated t-test with a +-1 point region of equivalence.

Run groups. 3e-4: results_esc50 (seed 42), results_esc50_seeds (seeds 1, 2),
results_esc50_e60 (60 epochs). The ablated arm at 1e-3: results_esc50_lr and
results_esc50_e60_lr. Every other rate: results_esc50_tune (seed 42, 30
epochs), results_esc50_tune_seeds (seeds 1, 2) and results_esc50_tune_e60
(60 epochs), with run names carrying the rate, e.g. esc50_cnn_lr1e3_seed1_fold2.

Usage:  python scripts/esc50_tuning.py [--json out.json]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seed_fold_analysis as sfa   # same tests and output as the main analysis

ROOT = sfa.ROOT
ARMS = ['hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512']
RATES = {'1e4': 1e-4, '3e4': 3e-4, '1e3': 1e-3, '3e3': 3e-3}
SHARED = {'hybrid': '3e4', 'cnn': '3e4', 'hybrid_ffn': '3e4', 'hybrid_noattn': '1e3', 'hybrid_ffn512': '3e4'}
FOLDS = range(1, 6)
RATIO = 0.3333


def run_dir(arm, tag, seed, fold, epochs):
    if tag == '3e4':
        g = 'results_esc50_e60' if epochs == 60 else ('results_esc50' if seed == 42 else 'results_esc50_seeds')
        return os.path.join(g, 'esc50_%s_seed%d_fold%d' % (arm, seed, fold))
    if tag == '1e3' and arm == 'hybrid_noattn':
        g = 'results_esc50_e60_lr' if epochs == 60 else 'results_esc50_lr'
        return os.path.join(g, 'esc50_hybrid_noattn_seed%d_fold%d' % (seed, fold))
    g = 'results_esc50_tune_e60' if epochs == 60 else ('results_esc50_tune' if seed == 42 else 'results_esc50_tune_seeds')
    return os.path.join(g, 'esc50_%s_lr%s_seed%d_fold%d' % (arm, tag, seed, fold))


def record(arm, tag, seed, fold, epochs):
    p = os.path.join(ROOT, run_dir(arm, tag, seed, fold, epochs), 'metrics.json')
    if not os.path.exists(p):
        return None
    r = json.load(open(p, encoding='utf-8'))
    tr = r['config']['train']
    assert tr['epochs'] == epochs and len(r['history']) == epochs, (p, 'schedule not complete')
    assert abs(float(tr['lr']) - RATES[tag]) < 1e-12, (p, tr['lr'])
    return r


def select():
    print('Selection: mean over five folds, seed 42, 30 epochs (validation / test macro-F1)')
    table, chosen = {}, {}
    for a in ARMS:
        table[a] = {}
        for tag in RATES:
            rs = [record(a, tag, 42, f, 30) for f in FOLDS]
            if any(r is None for r in rs):
                continue
            table[a][tag] = dict(val=float(np.mean([r['val']['macro_f1'] for r in rs])),
                                 test=float(np.mean([r['test']['macro_f1'] for r in rs])))
        if len(table[a]) == len(RATES):
            chosen[a] = max(table[a], key=lambda t: table[a][t]['val'])
        print('  %-14s %s  -> %s (shared: %s)' % (a, '  '.join(
            '%s %.3f / %.3f' % (t, v['val'], v['test']) for t, v in table[a].items()),
            chosen.get(a, 'incomplete'), SHARED[a]))
    return table, chosen


def grid(rates, epochs, metric='macro_f1'):
    data, missing = {}, []
    for a, tag in rates.items():
        label = a if a == 'hybrid' else '%s@%s' % (a, tag)   # 'hybrid' heads the Holm family
        data[label] = {}
        for s in sfa.SEEDS:
            for f in FOLDS:
                r = record(a, tag, s, f, epochs)
                if r is None:
                    missing.append(run_dir(a, tag, s, f, epochs))
                else:
                    data[label][(s, f)] = r['test'][metric]
    return data, missing


def compare(name, rates, epochs):
    data, missing = grid(rates, epochs)
    if missing:
        print('\n[%s] %d runs missing, e.g. %s; skipped' % (name, len(missing), missing[0]))
        return None
    acc, _ = grid(rates, epochs, 'accuracy')
    labels = list(data)                     # hybrid first: Holm family = hybrid vs each other arm
    arms = {}
    for x in labels:
        c = sfa.components(data[x], list(FOLDS), sfa.SEEDS)
        fm = np.asarray(c['fold_means'])
        am = np.array([np.mean([acc[x][(s, f)] for s in sfa.SEEDS]) for f in FOLDS])
        arms[x] = dict(mean=float(c['mean']), sd_fold_means=float(fm.std(ddof=1)), seed_sd=float(c['seed_sd']),
                       share_fold=float(c['share_fold']), fold_means=fm.tolist(),
                       accuracy=float(am.mean()), accuracy_sd_fold_means=float(am.std(ddof=1)))
    print('\n[%s] %d epochs, rates %s' % (name, epochs, rates))
    for x in labels:
        print('  %-22s macro-F1 %.4f +- %.4f  accuracy %.4f +- %.4f  seed sd %.4f' % (
            x, arms[x]['mean'], arms[x]['sd_fold_means'], arms[x]['accuracy'],
            arms[x]['accuracy_sd_fold_means'], arms[x]['seed_sd']))
    fam = sfa.family(name, labels, data, list(FOLDS), RATIO, 'hybrid')
    first = [max(labels, key=lambda x: arms[x]['fold_means'][i]) for i in range(len(FOLDS))]
    print('  first on per-fold seed means:', first)
    return dict(epochs=epochs, rates=rates, arms=arms, family=fam, first_by_fold=first)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--json'); a = ap.parse_args()
    table, chosen = select()
    out = dict(selection=table, chosen=chosen, shared=SHARED)
    if len(chosen) == len(ARMS):
        for epochs in (30, 60):
            out['tuned_e%d' % epochs] = compare('ESC-50, every arm at its ESC-50 rate', chosen, epochs)
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    sys.exit(main())
