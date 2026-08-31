"""Paired bootstrap over val images: is a per-class AP difference real?

The mAP bootstrap sd on this split is 0.0090, but mAP is the MEAN of five
per-class APs, so each individual class is noisier than the mAP that averages
them. Before spending a GPU run to chase "chair got 0.0116 worse", it is worth
knowing whether 0.0116 is even distinguishable from zero.

Paired, not independent: both models are scored on the SAME resampled set of
images every draw, so the shared difficulty of those images cancels and what is
left is the difference between the models.

Run:  python runs/v4/bootstrap_perclass.py --a runs/v4/val_old_single.json \
                                           --b runs/v4/val_nomosaic_single.json
"""
import argparse
import io
import json
import os
import sys

import numpy as np

GT_CLASSES = None

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'public', 'tools'))

import evaluate_predictions as EV


def load_preds(path):
    with io.open(path, encoding='utf-8-sig') as f:
        return {e['image_id']: e for e in json.load(f)}


def resample(gt_img, gt_ann, ids):
    """Bootstrap draw -> a ground truth where every drawn copy is its own image.

    The evaluator rejects duplicate image_ids, so a plain draw-with-replacement
    cannot be fed to it. Renaming each copy to `id#k` and cloning that image's
    annotations alongside it is the same bootstrap, expressed in a form the
    evaluator accepts: a repeated image contributes its boxes twice, which is
    exactly the reweighting a bootstrap is supposed to apply.
    """
    images, anns, mapping = [], [], []
    for k, i in enumerate(ids):
        key = '%s#%d' % (i, k)
        img = dict(gt_img[i])
        img['id'] = key
        images.append(img)
        for a in gt_ann.get(i, ()):
            b = dict(a)
            b['image_id'] = key
            anns.append(b)
        mapping.append((key, i))
    return {'classes': GT_CLASSES, 'images': images, 'annotations': anns}, mapping


def score_resampled(gt_sub, mapping, pred_map, classes, image_info):
    preds = []
    for key, orig in mapping:
        e = pred_map.get(orig)
        if e is None:
            continue
        out = dict(e)
        out['image_id'] = key
        preds.append(out)
    norm = EV.normalize_predictions(preds, classes, image_info, 100, False)
    return EV.evaluate(gt_sub, norm, classes, 0.5)


def score(gt_sub, pred_map, ids, classes, image_info):
    preds = [pred_map[i] for i in ids if i in pred_map]
    norm = EV.normalize_predictions(preds, classes, image_info, 100, False)
    return EV.evaluate(gt_sub, norm, classes, 0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ground_truth', default='public/annotations/val.json')
    p.add_argument('--a', required=True, help='baseline predictions')
    p.add_argument('--b', required=True, help='candidate predictions')
    p.add_argument('--draws', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    with io.open(args.ground_truth, encoding='utf-8-sig') as f:
        gt = json.load(f)
    classes, image_info = EV.validate_ground_truth(gt)
    all_ids = [i['id'] for i in gt['images']]

    A, B = load_preds(args.a), load_preds(args.b)

    full_a = score(gt, A, all_ids, classes, image_info)
    full_b = score(gt, B, all_ids, classes, image_info)

    global GT_CLASSES
    GT_CLASSES = gt['classes']
    gt_img = {i['id']: i for i in gt['images']}
    gt_ann = {}
    for a in gt['annotations']:
        gt_ann.setdefault(a['image_id'], []).append(a)

    rng = np.random.default_rng(args.seed)
    diffs = {c: [] for c in classes}
    diffs['__mAP__'] = []

    for k in range(args.draws):
        ids = list(rng.choice(all_ids, size=len(all_ids), replace=True))
        gsub, mapping = resample(gt_img, gt_ann, ids)
        csub, isub = EV.validate_ground_truth(gsub)
        ra = score_resampled(gsub, mapping, A, csub, isub)
        rb = score_resampled(gsub, mapping, B, csub, isub)
        for c in classes:
            diffs[c].append(rb['per_class'][c]['ap'] - ra['per_class'][c]['ap'])
        diffs['__mAP__'].append(rb['mAP@0.5'] - ra['mAP@0.5'])
        if (k + 1) % 25 == 0:
            print('  ... %d/%d draws' % (k + 1, args.draws), flush=True)

    print('\n%-10s %9s %9s %9s %8s %8s %s' %
          ('class', 'A', 'B', 'B-A', 'sd', 'sigma', 'verdict'))
    print('-' * 74)
    for c in list(classes) + ['__mAP__']:
        if c == '__mAP__':
            a, b = full_a['mAP@0.5'], full_b['mAP@0.5']
            name = 'mAP'
        else:
            a, b = full_a['per_class'][c]['ap'], full_b['per_class'][c]['ap']
            name = c
        d = np.asarray(diffs[c])
        sd = float(d.std(ddof=1))
        sig = (b - a) / sd if sd > 0 else 0.0
        # two-sided: how often does the bootstrap difference change sign?
        frac = float((d > 0).mean()) if (b - a) >= 0 else float((d < 0).mean())
        verdict = 'REAL' if abs(sig) >= 2.0 else ('weak' if abs(sig) >= 1.0 else 'NOISE')
        print('%-10s %9.4f %9.4f %+9.4f %8.4f %+8.2f  %-6s (same sign in %.0f%% of draws)'
              % (name, a, b, b - a, sd, sig, verdict, 100 * frac))

    print('\nsigma = observed difference / bootstrap sd of that difference.')
    print('|sigma| < 1 means the difference is smaller than the run-to-run wobble')
    print('of the measurement itself, and is not a basis for spending a GPU run.')


if __name__ == '__main__':
    main()
