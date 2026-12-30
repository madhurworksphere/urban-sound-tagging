"""Check that every reported run trained for its whole schedule.

A run stopped early under a one-cycle schedule never reaches the final
low-learning-rate phase (second review, item 1). For every metrics.json under
the results directories this compares the number of epochs in the training
history with the epochs the run was configured for, and lists any run that
stopped short. Runs moved to archive_early_stopped/ are not scanned.

Usage:  python scripts/check_schedules.py [--all]
        --all also prints the complete runs, grouped by directory
"""
import argparse, glob, json, os, sys

ROOT = os.environ.get('G2_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    short, counts = [], {}
    for p in sorted(glob.glob(os.path.join(ROOT, 'results*', '*', 'metrics.json'))):
        m = json.load(open(p, encoding='utf-8'))
        want = m.get('config', {}).get('train', {}).get('epochs')
        got = len(m.get('history') or [])
        g = os.path.relpath(p, ROOT).split(os.sep)[0]
        c = counts.setdefault(g, [0, 0])
        if want is None or got == 0:
            continue                      # pretrained probes without a history
        c[0] += 1
        if got < want:
            c[1] += 1; short.append((os.path.relpath(os.path.dirname(p), ROOT), got, want))
    for g, (n, s) in sorted(counts.items()):
        if a.all or s:
            print('%-28s %4d runs with a history, %d stopped short' % (g, n, s))
    for d, got, want in short:
        print('  SHORT  %-60s %d of %d epochs' % (d, got, want))
    print('%d run(s) stopped before the end of their schedule' % len(short))
    return 1 if short else 0


if __name__ == '__main__':
    sys.exit(main())
