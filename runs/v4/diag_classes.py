"""Per-class geometry of the training set, in the coordinate frame the loss sees.

backpack loses 0.6189 mAP to ranking and chair 0.4902, while laptop loses only
0.1568 - with all five ceilings above 0.85. The boxes are being found; they are
being scored in the wrong order. This asks whether the classes that rank badly
differ geometrically from the ones that rank well, because the assigner budget
(--topk) is a per-object constant and object size decides how many cells compete
for it.

Run:  python runs/v4/diag_classes.py
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.misc import CLASSES

STRIDES = (8, 16, 32)
IMG = 640

# AP and ranking loss measured on the shipped model (runs/v2/fp_analysis_tta.txt)
RANK_LOSS = {'bottle': 0.3907, 'cup': 0.3455, 'chair': 0.4902,
             'laptop': 0.1568, 'backpack': 0.6189}
AP = {'bottle': 0.5235, 'cup': 0.5622, 'chair': 0.3628,
      'laptop': 0.8207, 'backpack': 0.2713}


def load(split):
    with open('public/annotations/%s.json' % split, encoding='utf-8') as f:
        d = json.load(f)
    sizes = {}
    for img in d['images']:
        # annotations are in original pixels; letterbox scales by r = 640/max(h,w)
        sizes[img['id']] = (img.get('height'), img.get('width'))
    return d, sizes


def main():
    d, sizes = load('train')
    per = defaultdict(list)
    per_img = defaultdict(set)
    unknown_size = 0

    for a in d['annotations']:
        x1, y1, x2, y2 = (float(v) for v in a['bbox'])
        h, w = sizes.get(a['image_id'], (None, None))
        if not h or not w:
            unknown_size += 1
            continue
        r = IMG / max(h, w)                     # letterbox scale factor
        side = np.sqrt(max(x2 - x1, 0) * max(y2 - y1, 0)) * r
        per[a['class']].append(side)
        per_img[a['class']].add(a['image_id'])

    if unknown_size:
        print('(%d annotations had no image size and were skipped)' % unknown_size)

    print('\n%-10s %7s %7s %9s %9s %9s %9s %8s' %
          ('class', 'boxes', 'images', 'med px', 'p10', 'p90', 'cells@s8', 'rankloss'))
    print('-' * 78)
    rows = []
    for c in CLASSES:
        s = np.asarray(per[c])
        if not len(s):
            continue
        med = float(np.median(s))
        # a box of side `med` at stride 8 covers roughly (med/8)^2 cell centres
        cells = (med / STRIDES[0]) ** 2
        rows.append((c, len(s), len(per_img[c]), med, cells, RANK_LOSS.get(c, 0.0)))
        print('%-10s %7d %7d %9.1f %9.1f %9.1f %9.0f %8.4f'
              % (c, len(s), len(per_img[c]), med,
                 float(np.percentile(s, 10)), float(np.percentile(s, 90)),
                 cells, RANK_LOSS.get(c, 0.0)))

    print('\n--- does object size track ranking loss? ---')
    med = np.array([r[3] for r in rows])
    loss = np.array([r[5] for r in rows])
    cnt = np.array([r[1] for r in rows], dtype=float)
    if len(rows) > 2:
        print('  corr(median box size, ranking loss) = %+.3f' % np.corrcoef(med, loss)[0, 1])
        print('  corr(box count,       ranking loss) = %+.3f' % np.corrcoef(cnt, loss)[0, 1])

    print('\n--- assigner budget ---')
    print('  --topk is 10 POSITIVES PER OBJECT regardless of how big the object is.')
    for c, n, ni, m, cells, rl in rows:
        print('    %-10s median object offers ~%5.0f candidate cells at stride 8, '
              'topk takes 10 (%.1f%%)' % (c, cells, 100.0 * 10.0 / max(cells, 1)))


if __name__ == '__main__':
    main()
