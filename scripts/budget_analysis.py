"""Training-budget and learning-rate checks requested by the reviewer.

1. Budget: every arm retrained at 60 epochs instead of 30, all else equal.
   For each dataset it reports, per arm, the score at 30 and at 60 epochs on
   matched (seed, fold) cells, how many 60-epoch runs selected a checkpoint
   after epoch 30, and whether the differences between arms survive the
   longer budget.
2. Learning rate: the attention-ablated arm, which selected 1e-3 on the
   UrbanSound8K pilot, retrained at 1e-3 on ESC-50, US8K-Poly and SONYC-UST
   (it was trained at 3e-4 there), at 30 epochs and again at 60. This
   bounds the disclosed bias.

Usage:  python scripts/budget_analysis.py [--json out.json]
"""
import argparse, glob, json, os, re, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ['hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512']
NAME = re.compile(r'^(?:us8k|esc50|poly|sonyc)_(.+?)_seed(\d+)(?:_fold(\d+))?$')
BUDGET = {   # dataset: (30-epoch groups, 60-epoch group, metric, cell filter)
    'esc50': (['results_esc50', 'results_esc50_seeds'], 'results_esc50_e60', 'macro_f1', None),
    'us8k_fold1': (['results_5fold'], 'results_5fold_e60', 'macro_f1', lambda c: c == (42, 1)),
    # all ten folds at seed 42 (third review, major 4.2); the narrow control has
    # no 60-epoch runs on UrbanSound8K and drops out of this comparison
    'us8k': (['results_5fold'], 'results_5fold_e60', 'macro_f1', lambda c: c[0] == 42),
    'poly': (['results_poly'], 'results_poly_e60', 'macro_auprc', None),
    'sonyc': (['results_sonyc'], 'results_sonyc_e60', 'micro_auprc', None),
}
LR = {       # dataset: (group at 3e-4, group at 1e-3, metric)
    'esc50': (['results_esc50', 'results_esc50_seeds'], 'results_esc50_lr', 'macro_f1'),
    'poly': (['results_poly'], 'results_poly_lr', 'macro_auprc'),
    'sonyc': (['results_sonyc'], 'results_sonyc_lr', 'micro_auprc'),
    'esc50_e60': (['results_esc50_e60'], 'results_esc50_e60_lr', 'macro_f1'),
    'poly_e60': (['results_poly_e60'], 'results_poly_e60_lr', 'macro_auprc'),
    'sonyc_e60': (['results_sonyc_e60'], 'results_sonyc_e60_lr', 'micro_auprc'),
}


def load(groups, metric):
    d = {}
    for g in groups:
        for p in glob.glob(os.path.join(ROOT, g, '*', 'metrics.json')):
            m = NAME.match(os.path.basename(os.path.dirname(p)))
            if not m:
                continue
            j = json.load(open(p))
            cell = (int(m.group(2)), int(m.group(3) or 0))
            d.setdefault(m.group(1), {})[cell] = (j['test'][metric], j.get('best_epoch'))
    return d


def pts(x):
    return 100 * np.asarray(x)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--json'); a = ap.parse_args()
    out = {'budget': {}, 'lr': {}}
    for ds, (short, long_, metric, keep) in BUDGET.items():
        s, l = load(short, metric), load([long_], metric)
        arms = [x for x in ARMS if x in s and x in l]
        if not arms:
            print('\n[%s] no 60-epoch results yet' % ds); continue
        cells = sorted(set.intersection(*[set(s[x]) & set(l[x]) for x in arms]))
        if keep:
            cells = [c for c in cells if keep(c)]
        if not cells:   # e.g. 60-epoch runs still being retrained
            print('\n[%s] no cell has both budgets for every arm yet' % ds); continue
        missing = {x: len(l[x]) for x in arms}
        print('\n[%s] %s, %d matched cells per arm (60-epoch runs present: %s)' % (ds, metric, len(cells), missing))
        if len(arms) < 5:
            print('  incomplete: arms present %s' % arms)
        res = {}
        print('  %-14s %8s %8s %8s %7s %12s %10s' % ('arm', '30 ep', '60 ep', 'change', 'sd', 'best ep 60', 'after 30'))
        for x in arms:
            v30 = np.array([s[x][c][0] for c in cells]); v60 = np.array([l[x][c][0] for c in cells])
            be = np.array([l[x][c][1] for c in cells])
            d = pts(v60 - v30)
            p = stats.ttest_rel(v60, v30).pvalue if len(cells) > 1 else float('nan')
            res[x] = dict(mean30=v30.mean(), mean60=v60.mean(), change=d.mean(),
                          sd=d.std(ddof=1) if len(d) > 1 else 0.0, p=p,
                          best_epochs=be.tolist(), after30=int((be > 30).sum()), n=len(cells))
            print('  %-14s %8.4f %8.4f %+8.2f %7.2f %12s %7d/%d' % (
                x, v30.mean(), v60.mean(), d.mean(), res[x]['sd'],
                '%d-%d' % (be.min(), be.max()), res[x]['after30'], len(cells)))
        pairs = [('hybrid', 'cnn'), ('hybrid', 'hybrid_ffn'), ('hybrid_ffn', 'hybrid_noattn'),
                 ('hybrid', 'hybrid_noattn'), ('cnn', 'hybrid_ffn'), ('hybrid', 'hybrid_ffn512'),
                 ('hybrid_ffn512', 'hybrid_noattn'), ('hybrid_ffn', 'hybrid_ffn512')]
        print('  %-28s %9s %9s %9s' % ('difference (points)', '30 ep', '60 ep', 'shift'))
        res['pairs'] = {}
        for x, y in pairs:
            if x in arms and y in arms:
                d30 = pts([s[x][c][0] - s[y][c][0] for c in cells]).mean()
                d60 = pts([l[x][c][0] - l[y][c][0] for c in cells]).mean()
                res['pairs']['%s - %s' % (x, y)] = dict(d30=d30, d60=d60)
                print('  %-28s %+9.2f %+9.2f %+9.2f' % ('%s - %s' % (x, y), d30, d60, d60 - d30))
        order30 = sorted(arms, key=lambda x: -res[x]['mean30']); order60 = sorted(arms, key=lambda x: -res[x]['mean60'])
        print('  ranking 30:', ' > '.join(order30)); print('  ranking 60:', ' > '.join(order60))
        res['rank30'], res['rank60'] = order30, order60
        out['budget'][ds] = res

    for ds, (base, lrg, metric) in LR.items():
        s = load(base, metric).get('hybrid_noattn', {}); l = load([lrg], metric).get('hybrid_noattn', {})
        cells = sorted(set(s) & set(l))
        if not cells:
            print('\n[%s] no 1e-3 results for the ablated arm yet' % ds); continue
        v3 = np.array([s[c][0] for c in cells]); v1 = np.array([l[c][0] for c in cells])
        d = pts(v1 - v3)
        others = {x: np.mean([v[0] for v in load(base, metric)[x].values()]) for x in ARMS
                  if x in load(base, metric)}
        print('\n[%s] ablated arm, %s, %d matched cells: 3e-4 %.4f -> 1e-3 %.4f (%+.2f points, sd %.2f)' % (
            ds, metric, len(cells), v3.mean(), v1.mean(), d.mean(), d.std(ddof=1) if len(d) > 1 else 0))
        print('  other arms at 3e-4:', ' '.join('%s=%.4f' % kv for kv in others.items()))
        out['lr'][ds] = dict(n=len(cells), mean_3e4=v3.mean(), mean_1e3=v1.mean(), change=d.mean(),
                             sd=d.std(ddof=1) if len(d) > 1 else 0.0,
                             best_epochs_1e3=[l[c][1] for c in cells], others_3e4=others)
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    sys.exit(main())
