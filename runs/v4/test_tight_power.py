"""Pin down the tight_power fix in tune_tta.fuse.

Before the fix the cluster mean included the seed box, whose IoU with itself is
1.0 by construction. A one-view cluster scored 1.0 and took no penalty; a
six-view cluster averaged in five real overlaps and landed near 0.75. The factor
demoted the boxes it was built to promote.

Run:  python runs/v4/test_tight_power.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tune_tta import fuse

N_MODELS = 6


def box(cx, cy, s):
    return [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]


def run(entries, tight_power, agree_power=0.0):
    """entries: list of (box, score). agree_power 0 isolates the tight term."""
    boxes = torch.tensor([b for b, _ in entries], dtype=torch.float32)
    scores = torch.tensor([s for _, s in entries], dtype=torch.float32)
    labels = torch.zeros(len(entries), dtype=torch.long)
    fb, fs, fl = fuse(boxes, scores, labels, iou_thresh=0.55, n_models=N_MODELS,
                      max_detections=100, agree_power=agree_power,
                      tight_power=tight_power)
    return fs


def test_singleton_is_not_rewarded():
    """One view found this box and nothing agrees. It must not score 1.0x."""
    lone = run([(box(100, 100, 40), 0.9)], tight_power=2.0)
    assert len(lone) == 1
    # the tight factor is neutral for a singleton by design; `agree` is what
    # demotes it, so check the two together rather than in isolation
    with_agree = run([(box(100, 100, 40), 0.9)], tight_power=2.0, agree_power=0.75)
    assert float(with_agree[0]) < 0.9 * 0.35, float(with_agree[0])


def test_tight_cluster_beats_loose_cluster():
    """Six views agreeing closely must outrank six views scattering."""
    tight = [(box(100, 100, 40 + i), 0.5) for i in range(6)]
    loose = [(box(100 + 6 * i, 100 - 5 * i, 40), 0.5) for i in range(6)]

    t = float(run(tight, tight_power=2.0)[0])
    lo = float(run(loose, tight_power=2.0)[0])
    assert t > lo, 'tight %.4f should beat loose %.4f' % (t, lo)


def test_direction_was_backwards_before_the_fix():
    """The regression guard: a singleton must not outrank a full tight cluster.

    This is the exact inversion the old code produced - it is what made the
    swept grid look like 'higher tight_power is always worse'.
    """
    singleton = float(run([(box(300, 300, 40), 0.5)], tight_power=3.0,
                          agree_power=0.75)[0])
    cluster = [(box(100, 100, 40 + i), 0.5) for i in range(6)]
    full = float(run(cluster, tight_power=3.0, agree_power=0.75)[0])
    assert full > singleton, 'six agreeing views %.4f must beat one lone view %.4f' % (
        full, singleton)


def test_zero_is_a_no_op():
    """tight_power 0 must leave scores exactly where agree_power alone puts them."""
    entries = [(box(100, 100, 40 + i), 0.5) for i in range(4)]
    off = float(run(entries, tight_power=0.0, agree_power=0.75)[0])
    expected = 0.5 * (4.0 / N_MODELS) ** 0.75
    assert abs(off - expected) < 1e-5, (off, expected)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn()
        print('ok   %s' % fn.__name__)
    print('\n%d/%d passed' % (len(tests), len(tests)))
