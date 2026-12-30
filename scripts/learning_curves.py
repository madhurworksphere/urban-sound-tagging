"""Validation learning curves on ESC-50 at the two training budgets.

Mean validation macro-F1 by epoch for each arm over the fifteen fold x seed
runs of each budget (five folds; seeds 1, 2 and 42), each arm at its selected
learning rate as in the ESC-50 table (3e-4; 1e-3 for the ablated arm, from
results_esc50_lr and results_esc50_e60_lr). The 30- and 60-epoch runs are
separate trainings, each with its own one-cycle schedule, so the first 30
epochs of a 60-epoch run are not a 30-epoch run.

The script checks that the runs it averages reproduce the table's test means,
then reports the hybrid's validation lead over the baseline at the end of the
30-epoch runs and at epochs 30 and 60 of the 60-epoch runs, the last epoch
at which the hybrid leads every arm in the 60-epoch runs, and the spread of
the arms at epoch 60. The narrow control (hybrid_ffn512, 3e-4) joins when all
fifteen of its runs exist at both budgets; its test means are reported, not
checked, because they postdate the table.

Usage:  python scripts/learning_curves.py [--json out.json]
"""
import argparse, glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ['hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512']
GROUPS = {30: {'hybrid': ['results_esc50', 'results_esc50_seeds'], 'cnn': ['results_esc50', 'results_esc50_seeds'],
               'hybrid_ffn': ['results_esc50', 'results_esc50_seeds'], 'hybrid_noattn': ['results_esc50_lr'],
               'hybrid_ffn512': ['results_esc50', 'results_esc50_seeds']},
          60: {'hybrid': ['results_esc50_e60'], 'cnn': ['results_esc50_e60'], 'hybrid_ffn': ['results_esc50_e60'],
               'hybrid_noattn': ['results_esc50_e60_lr'], 'hybrid_ffn512': ['results_esc50_e60']}}
TABLE = {30: {'hybrid': 0.652, 'cnn': 0.610, 'hybrid_ffn': 0.595, 'hybrid_noattn': 0.625},   # test macro-F1
         60: {'hybrid': 0.713, 'cnn': 0.719, 'hybrid_ffn': 0.723, 'hybrid_noattn': 0.727}}


def runs(epochs, arm, strict=True):
    out = []
    for g in GROUPS[epochs][arm]:
        for p in sorted(glob.glob(os.path.join(ROOT, g, 'esc50_%s_seed*_fold*' % arm, 'metrics.json'))):
            m = json.load(open(p))
            assert m['config']['train']['epochs'] == epochs, p
            out.append(m)
    complete = len(out) == 15 and len({(m['seed'], m['run'].rsplit('_fold', 1)[1]) for m in out}) == 15
    assert complete or not strict, (epochs, arm, len(out))
    return out if complete else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json')
    a = ap.parse_args()
    global ARMS
    if any(runs(ep, 'hybrid_ffn512', strict=False) is None for ep in (30, 60)):
        print('narrow control incomplete at one budget: left out')
        ARMS = [x for x in ARMS if x != 'hybrid_ffn512']
    curves, tests = {}, {}
    for ep in (30, 60):
        curves[ep], tests[ep] = {}, {}
        for arm in ARMS:
            ms = runs(ep, arm)
            h = np.array([[e['val_macro_f1'] for e in m['history']] for m in ms])
            assert h.shape == (15, ep), (ep, arm, h.shape)   # every run completed its schedule
            test = np.mean([m['test']['macro_f1'] for m in ms])
            if arm in TABLE[ep]:
                assert round(test, 3) == TABLE[ep][arm], ('runs do not reproduce the ESC-50 table', ep, arm, test)
            curves[ep][arm], tests[ep][arm] = h.mean(0), float(test)
    c30, c60 = curves[30], curves[60]
    best_other = np.max([c60[x] for x in ARMS if x != 'hybrid'], axis=0)
    leads = np.where(c60['hybrid'] > best_other)[0] + 1
    last_lead = int(leads.max())
    out = dict(
        curves={str(ep): {arm: c.tolist() for arm, c in cs.items()} for ep, cs in curves.items()},
        lead_over_cnn_end_of_30=float(100 * (c30['hybrid'][-1] - c30['cnn'][-1])),
        lead_over_cnn_epoch30_of_60=float(100 * (c60['hybrid'][29] - c60['cnn'][29])),
        lead_over_cnn_epoch60=float(100 * (c60['hybrid'][-1] - c60['cnn'][-1])),
        last_epoch_hybrid_leads_all_60=last_lead,
        regains_lead_after=bool(np.any(c60['hybrid'][last_lead:] > best_other[last_lead:])),
        spread_epoch60=float(100 * (max(c60[x][-1] for x in ARMS) - min(c60[x][-1] for x in ARMS))),
        rise_last10_30={x: float(100 * (c30[x][-1] - c30[x][-11])) for x in ARMS},
        test_means={str(ep): t for ep, t in tests.items()})
    print('validation macro-F1, mean of 15 runs per arm')
    for ep in (30, 60):
        marks = [e for e in (1, 5, 10, 15, 20, 25, 30, 40, 50, 60) if e <= ep]
        print('  %d-epoch runs   ' % ep + ' '.join('%6s' % ('e%d' % e) for e in marks))
        for arm in ARMS:
            print('  %-15s ' % arm + ' '.join('%6.3f' % curves[ep][arm][e - 1] for e in marks))
    print('hybrid minus cnn: %+.1f at the end of the 30-epoch runs; %+.1f at epoch 30 and %+.1f at epoch 60 of the '
          '60-epoch runs' % (out['lead_over_cnn_end_of_30'], out['lead_over_cnn_epoch30_of_60'], out['lead_over_cnn_epoch60']))
    print('60-epoch runs: the hybrid leads every arm until epoch %d%s; the %d arms end within %.1f points' % (
        last_lead, ' (and later regains the lead)' if out['regains_lead_after'] else '', len(ARMS), out['spread_epoch60']))
    print('test macro-F1 means: ' + '; '.join('%d ep: ' % ep + ', '.join('%s %.3f' % (x, t[x]) for x in ARMS)
                                         for ep, t in tests.items()))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
        print('wrote', a.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
