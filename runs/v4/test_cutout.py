"""Unit test for the hand-written, bbox-aware cutout.

The albumentations version it replaces kept a full label under a hole that erased
100% of the object. These cases pin down that this one does not.

Run:  python runs/v4/test_cutout.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.augmentations import cutout, PAD_VALUE


def frame():
    return np.full((400, 400, 3), 40, dtype=np.uint8)


def test_off_by_default():
    img, boxes, labels = cutout(frame(), [[10, 10, 50, 50]], [0])
    assert boxes == [[10, 10, 50, 50]] and (img == 40).all(), 'prob 0 must be a no-op'


def test_erases_pixels():
    img, _, _ = cutout(frame(), [], [], prob=1.0, rng=np.random.default_rng(0))
    assert (img == PAD_VALUE).any(), 'a hole should have been painted'


def test_swallowed_box_loses_its_label():
    """One hole covering the whole frame: every label must go."""
    img, boxes, labels = cutout(frame(), [[100, 100, 140, 140]], [3], prob=1.0,
                                num_holes=(1, 1), hole_frac=(1.0, 1.0),
                                rng=np.random.default_rng(0))
    assert boxes == [] and labels == [], 'a fully erased object kept its label'
    assert (img == PAD_VALUE).all()


def test_untouched_box_survives():
    """Holes confined to the top-left cannot reach a box in the bottom-right."""
    kept = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        _, boxes, _ = cutout(frame(), [[300, 300, 380, 380]], [1], prob=1.0,
                             num_holes=(1, 3), hole_frac=(0.04, 0.12), rng=rng)
        kept += len(boxes)
    assert kept > 190, 'a small far-away hole should almost never drop the box (%d/200)' % kept


def test_partial_occlusion_is_kept():
    """Erasing 25% of an object is the regulariser working, not label noise."""
    img = frame()
    # hole across the left quarter of a 200x200 box at (100,100)-(300,300)
    out, boxes, labels = cutout(img, [[100.0, 100.0, 300.0, 300.0]], [2], prob=1.0,
                                num_holes=(1, 1), hole_frac=(0.125, 0.125),
                                rng=np.random.default_rng(7))
    assert len(boxes) == 1, 'a 50x50 hole must not delete a 200x200 object'


def test_labels_stay_aligned():
    """Dropping box i must drop label i, not label 0."""
    boxes = [[0.0, 0.0, 40.0, 40.0], [180.0, 180.0, 220.0, 220.0]]
    _, kept_boxes, kept_labels = cutout(
        frame(), boxes, [4, 1], prob=1.0, num_holes=(1, 1), hole_frac=(1.0, 1.0),
        rng=np.random.default_rng(0))
    assert kept_boxes == [] and kept_labels == []

    # and a hole that reaches neither keeps both, in order
    _, kept_boxes, kept_labels = cutout(
        frame(), boxes, [4, 1], prob=1.0, num_holes=(1, 1), hole_frac=(0.01, 0.02),
        rng=np.random.default_rng(3))
    assert kept_labels == [4, 1], kept_labels


def test_prob_is_respected():
    fired = 0
    for seed in range(500):
        img, _, _ = cutout(frame(), [], [], prob=0.3, rng=np.random.default_rng(seed))
        fired += bool((img == PAD_VALUE).any())
    assert 100 < fired < 200, 'expected ~150/500 firings at prob 0.3, got %d' % fired


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn()
        print('ok   %s' % fn.__name__)
    print('\n%d/%d passed' % (len(tests), len(tests)))
