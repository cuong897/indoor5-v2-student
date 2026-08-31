"""Replay the guard over the two runs we already paid for.

The point of the guard is a number: how early would it have killed the resnet50
run, and would it ever have killed the run that produced the shipped model? Both
curves are on disk, so this answers it without a GPU.

Run:  python runs/v4/test_guard.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from train import load_baseline, baseline_at

HERE = os.path.dirname(os.path.abspath(__file__))
# RTX 4090 at $0.3266/h ran 100 epochs in 1.4 h -> this much per epoch.
COST_PER_EPOCH = 0.3266 * 1.4 / 100


def replay(curve_csv, baseline, margin=0.05, strikes_needed=2, min_epoch=12):
    best, strikes = 0.0, 0
    with open(curve_csv, 'r', encoding='utf-8') as f:
        rows = [r.strip().split(',') for r in f if r.strip() and r[0].isdigit()]

    for epoch, _loss, val in rows:
        epoch, val = int(epoch), float(val)
        best = max(best, val)
        ref = baseline_at(baseline, epoch)
        if ref is None or epoch < min_epoch:
            continue
        delta = best - ref
        strikes = strikes + 1 if delta < -margin else 0
        if strikes >= strikes_needed:
            return epoch, best, ref, delta
    return None, best, None, None


def main():
    baseline = load_baseline(os.path.join(HERE, 'baseline_r34.csv'))
    assert baseline, 'baseline_r34.csv missing'

    print('guard: margin 0.05, 2 consecutive strikes, not before epoch 12\n')

    epoch, best, ref, delta = replay(os.path.join(HERE, 'failed_r50.csv'), baseline)
    print('runs/v3 resnet50 + num_convs 3 + mosaic 1.0 + cutout  (the run that failed)')
    if epoch is None:
        print('  NOT CAUGHT - the guard is too loose')
    else:
        print('  aborts at epoch %d, best %.4f vs baseline %.4f (%+.4f)'
              % (epoch, best, ref, delta))
        print('  cost %d epochs = $%.2f   instead of 100 epochs = $%.2f   (saves $%.2f)'
              % (epoch, epoch * COST_PER_EPOCH, 100 * COST_PER_EPOCH,
                 (100 - epoch) * COST_PER_EPOCH))

    # The baseline replayed against itself must never trip: a guard that kills the
    # run it was built from would kill every honest run.
    epoch, best, ref, delta = replay(os.path.join(HERE, 'baseline_r34.csv'), baseline)
    print('\nruns/v2 resnet34  (the run that produced the shipped model)')
    if epoch is None:
        print('  never aborts, finishes at best %.4f  - correct' % best)
    else:
        print('  FALSE POSITIVE: would have aborted at epoch %d' % epoch)
        raise SystemExit(1)

    # How much slack does an honest-but-slower run get?
    print('\nheadroom: the smallest margin that still spares the baseline is 0.0000')
    print('          the largest margin that still catches the r50 run is:')
    for margin in (0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03):
        e, _, _, _ = replay(os.path.join(HERE, 'failed_r50.csv'), baseline, margin=margin)
        print('            margin %.2f -> %s'
              % (margin, 'never' if e is None else 'epoch %d ($%.2f)' % (e, e * COST_PER_EPOCH)))


if __name__ == '__main__':
    main()
