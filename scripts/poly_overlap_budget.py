"""Macro-AUPRC on US8K-Poly by exact event count, at 30 and 60 epochs, three seeds.

Usage:  python scripts/poly_overlap_budget.py [--json out.json]
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import multi_label_metrics

SEEDS = (42, 1, 2)
ARMS = ('cnn', 'hybrid', 'hybrid_ffn', 'hybrid_noattn')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--json'); a = ap.parse_args()
    ann = pd.read_csv(os.path.join(ROOT, 'data/us8k-poly/annotations.csv'))
    n = ann[ann.split == 'test'].reset_index(drop=True)['n_events'].to_numpy()
    out = {}
    for group in ('results_poly', 'results_poly_e60'):
        res = {}
        for arm in ARMS:
            for seed in SEEDS:
                d = os.path.join(ROOT, group, 'poly_%s_seed%d' % (arm, seed))
                z = np.load(os.path.join(d, 'predictions_test.npz'))
                m = json.load(open(os.path.join(d, 'metrics.json'), encoding='utf-8'))
                assert len(z['y_true']) == len(n)
                for k in (1, 2, 3, 4, 'all'):
                    s = np.ones(len(n), bool) if k == 'all' else n == k
                    r = multi_label_metrics(z['y_true'][s], z['logits'][s], m['classes'], tune_thresholds=False)
                    res.setdefault(arm, {}).setdefault(str(k), []).append(r['macro_auprc'])
                assert abs(res[arm]['all'][-1] - m['test']['macro_auprc']) < 1e-3, (group, arm, seed)
        out[group] = res
        print('\n==', group, '(seed order 42, 1, 2)')
        for k in ('1', '2', '3', '4', 'all'):
            v = {x: np.array(res[x][k]) for x in ARMS}
            h, c, f = v['hybrid'], v['cnn'], v['hybrid_ffn']
            print(k.rjust(4), ' '.join('%s %.3f' % (x, v[x].mean()) for x in ARMS),
                  '| h-c %+.2f [%s]' % (100 * (h - c).mean(), ' '.join('%+.2f' % q for q in 100 * (h - c))),
                  '| h-ffn %+.2f [%s]' % (100 * (h - f).mean(), ' '.join('%+.2f' % q for q in 100 * (h - f))))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
