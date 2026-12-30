"""Decomposing the encoder's contribution with the two depth-matched controls.

On the multi-label datasets every arm is trained with several seeds on one
split, so each comparison is paired by seed. For each budget it reports every
arm's mean and standard deviation across seeds, the pooled seed standard
deviation, and these paired differences, in points, with a paired t-test over
seeds and a 95 per cent t interval:

  encoder                  hybrid        - ablated        everything the encoder adds
  depth (wide)             depth-matched - ablated        depth, with the wide feed-forward layers
  attention vs width       hybrid        - depth-matched  attention against equal feed-forward capacity
  depth (narrow)           narrow        - ablated        depth at the hybrid's own width
  attention with params    hybrid        - narrow         attention together with its parameters
  width                    depth-matched - narrow         doubling the feed-forward width

The two attention terms bound the contribution of self-attention: one charges
it for its parameters, the other credits it with them. The tests compare seeds
on a single split, so they measure training variation, not generalisation to
other recordings.

Usage:  python scripts/decomposition.py [--json results_poly_e60/decomposition.json]
"""
import argparse, glob, json, os, re, sys
import numpy as np
from scipy import stats

ROOT = os.environ.get('G2_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = re.compile(r'^(?:poly|sonyc)_(.+?)_seed(\d+)$')
DESIGN = {   # name: (groups at the shared rate, group with the ablated arm at 1e-3, metrics)
    'poly_30': (['results_poly'], 'results_poly_lr', ['macro_auprc', 'micro_auprc', 'macro_f1']),
    'poly_60': (['results_poly_e60'], 'results_poly_e60_lr', ['macro_auprc', 'micro_auprc', 'macro_f1']),
    'sonyc_30': (['results_sonyc'], 'results_sonyc_lr', ['micro_auprc', 'macro_auprc', 'macro_f1']),
    'sonyc_60': (['results_sonyc_e60', 'results_sonyc_e60_seeds'], 'results_sonyc_e60_lr', ['micro_auprc', 'macro_auprc', 'macro_f1']),
}
TERMS = [
    ('encoder', 'hybrid', 'hybrid_noattn'),
    ('depth (wide)', 'hybrid_ffn', 'hybrid_noattn'),
    ('attention vs width', 'hybrid', 'hybrid_ffn'),
    ('depth (narrow)', 'hybrid_ffn512', 'hybrid_noattn'),
    ('attention with params', 'hybrid', 'hybrid_ffn512'),
    ('width', 'hybrid_ffn', 'hybrid_ffn512'),
    ('hybrid - cnn', 'hybrid', 'cnn'),
]


def load(groups):
    d = {}
    for g in groups:
        for p in glob.glob(os.path.join(ROOT, g, '*', 'metrics.json')):
            m = NAME.match(os.path.basename(os.path.dirname(p)))
            if m:
                j = json.load(open(p))
                d.setdefault(m.group(1), {})[int(m.group(2))] = dict(j['test'], best_epoch=j.get('best_epoch'),
                                                                      epochs_run=len(j.get('history') or []))
    return d


def paired(x, y):
    d = 100 * (np.asarray(x) - np.asarray(y)); n = len(d)
    out = dict(n=n, mean=d.mean(), values=d.tolist(), positive=int((d > 0).sum()))
    if n > 1:
        sd = d.std(ddof=1); se = sd / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
        out.update(sd=sd, p=float(2 * stats.t.sf(abs(d.mean() / se), n - 1)) if se > 0 else 0.0,
                   ci95=(d.mean() - tc * se, d.mean() + tc * se))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--json'); a = ap.parse_args()
    out = {}
    for name, (groups, lr_group, metrics) in DESIGN.items():
        data = load(groups)
        if lr_group:
            got = load([lr_group]).get('hybrid_noattn')
            if got:
                data['hybrid_noattn@1e-3'] = got
        if not data:
            print('\n[%s] no runs yet' % name); continue
        seeds = sorted(set.intersection(*[set(v) for k, v in data.items() if k != 'hybrid_noattn@1e-3']))
        print('\n[%s] seeds common to all arms: %s | runs: %s' % (name, seeds, {k: sorted(v) for k, v in data.items()}))
        res = dict(seeds=seeds, arms={}, terms={})
        for metric in metrics:
            print('  %s' % metric)
            arms = {}
            for arm, runs in data.items():
                ss = [s for s in seeds if s in runs]
                v = np.array([runs[s][metric] for s in ss])
                arms[arm] = dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else 0.0, seeds=ss,
                                 epochs_run=[runs[s]['epochs_run'] for s in ss])
                print('    %-20s %.4f +- %.4f  (seeds %s, epochs run %s)' % (
                    arm, arms[arm]['mean'], arms[arm]['sd'], ss, arms[arm]['epochs_run']))
            core = [k for k in ('hybrid', 'cnn', 'hybrid_ffn', 'hybrid_noattn', 'hybrid_ffn512') if k in arms]
            if len(seeds) > 1:
                pooled = 100 * np.sqrt(np.mean([arms[k]['sd'] ** 2 for k in core]))
                print('    pooled seed sd over %s: %.2f points' % (core, pooled))
                arms['_pooled_seed_sd'] = pooled
            res['arms'][metric] = arms
            terms = {}
            for label, x, y in TERMS + [(t + ' @1e-3', a_, 'hybrid_noattn@1e-3') for t, a_, b_ in TERMS if b_ == 'hybrid_noattn']:
                if x in data and y in data:
                    ss = [s for s in seeds if s in data[x] and s in data[y]]
                    r = paired([data[x][s][metric] for s in ss], [data[y][s][metric] for s in ss])
                    terms[label] = r
                    extra = ('  sd %.2f  p %.3f  95%% CI [%+.2f, %+.2f]' % (r['sd'], r['p'], *r['ci95'])) if 'sd' in r else ''
                    print('    %-28s %+6.2f  (%d/%d seeds positive)%s' % (label, r['mean'], r['positive'], r['n'], extra))
            res['terms'][metric] = terms
        out[name] = res
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    sys.exit(main())
