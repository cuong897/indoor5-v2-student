"""Grid-search the inference thresholds against the *TTA* output.

``tune_postprocess.py`` caches one forward pass and sweeps conf/NMS on it. That
answer does not carry over to the shipped configuration: with TTA the single
``--nms_thresh`` is used for two different jobs - suppressing duplicates inside
each of the six views, and deciding which boxes across views belong to the same
cluster - and the best value for those two jobs need not be the same number.

This script runs the six views once, and for every candidate ``(conf, view_nms)``
keeps only the post-NMS survivors (at most ``max_detections`` per view, already
mapped back to original-image pixels). Caching *after* NMS instead of before is
what makes the sweep fit in memory: the raw decoded pyramid is ~8k boxes per
view, the survivors are ~100.

The fusion threshold is then swept offline over those cached survivors, by
coordinate descent rather than a full product, because each fusion pass costs a
full weighted_box_fusion over the split.

    python tune_tta.py --output runs/v2/tune_tta.json

Boxes are cached with the horizontal flip already undone and in the same order
predict.py concatenates them (scales outer, flip inner), so the fused result is
bit-for-bit what predict.py would have produced for the same thresholds.
"""

import argparse
import json
import os
import sys

import cv2
import torch
from tqdm import tqdm

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'public', 'tools'))

from utils.detector import SimpleDetector, infer_arch_from_state_dict
from utils.misc import CLASSES
from utils.nms import decode_all_predictions, per_class_nms, weighted_box_fusion
from utils.preprocess import preprocess_bgr

torch.set_num_threads(min(8, os.cpu_count() or 8))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ground_truth', default='./public/annotations/val.json')
    p.add_argument('--image_dir', default='./public/val/images')
    p.add_argument('--model_path', default='./models/best.pth')
    p.add_argument('--img_size', type=int, default=0)
    p.add_argument('--resize_mode', default='')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='Use only the first N images')
    p.add_argument('--tta_scales', default='1.0,0.75,1.25')
    p.add_argument('--conf_grid', default='0.02,0.01,0.005')
    p.add_argument('--view_nms_grid', default='0.40,0.45,0.50,0.55,0.60,0.65')
    p.add_argument('--fuse_iou_grid', default='0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75')
    p.add_argument('--agree_power_grid', default='0.0,0.25,0.5,0.75,1.0,1.5')
    p.add_argument('--tight_power_grid', default='0.0,0.5,1.0,2.0,3.0')
    p.add_argument('--base_conf', type=float, default=0.01)
    p.add_argument('--base_view_nms', type=float, default=0.50)
    p.add_argument('--base_fuse_iou', type=float, default=0.50)
    p.add_argument('--max_detections', type=int, default=100)
    p.add_argument('--output', default='')
    return p.parse_args()


def load_model(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    meta = {}
    if isinstance(ckpt, dict) and not any(torch.is_tensor(v) for v in ckpt.values()):
        meta = {k: v for k, v in ckpt.items() if not k.endswith('state_dict')}
        state = ckpt.get('model_state_dict') or ckpt.get('ema_state_dict')
    else:
        state = ckpt

    levels, num_convs, use_obj, backbone = infer_arch_from_state_dict(state)
    if 'levels' in meta:
        levels = tuple(int(v) for v in meta['levels'])

    model = SimpleDetector(num_classes=len(CLASSES), pretrained_backbone=False,
                           levels=levels, num_convs=num_convs, use_obj=use_obj,
                           backbone=backbone)
    model.load_state_dict(state, strict=False)
    return model.to(device).eval(), meta


@torch.no_grad()
def build_caches(model, infos, args, size, mode, device, confs, view_nmss):
    """caches[(conf, view_nms)][i] = [M, 6] tensor of x1 y1 x2 y2 score label.

    Rows are in predict.py's concatenation order. One forward pass feeds every
    (conf, view_nms) pair, since NMS is cheap next to the network.
    """
    scales = [float(s) for s in args.tta_scales.split(',') if s.strip()]
    n_views = len(scales) * 2
    n = len(infos)
    caches = {key: [[] for _ in range(n)] for key in
              ((c, v) for c in confs for v in view_nmss)}
    hw = [None] * n
    keep_thresh = min(confs) * 0.4

    for scale in scales:
        view_size = max(64, int(round(size * scale / 32)) * 32)
        for start in tqdm(range(0, n, args.batch_size),
                          desc=f"forward x{scale} ({view_size}px)"):
            chunk = infos[start:start + args.batch_size]
            tensors, metas, slots = [], [], []
            for offset, info in enumerate(chunk):
                img = cv2.imread(os.path.join(args.image_dir, info['id']))
                if img is None:
                    continue
                tensor, meta = preprocess_bgr(img, view_size, mode=mode)
                tensors.append(tensor)
                metas.append(meta)
                slots.append(start + offset)
                hw[start + offset] = (info['height'], info['width'])
            if not tensors:
                continue

            batch = torch.stack(tensors).to(device)
            for flip in (False, True):
                inp = torch.flip(batch, dims=[3]) if flip else batch
                decoded = decode_all_predictions(model(inp), model.strides, view_size,
                                                 num_classes=len(CLASSES))
                for i, dec in enumerate(decoded):
                    boxes, scores = dec['boxes'], dec['scores']
                    keep = scores.max(1).values > keep_thresh
                    boxes, scores = boxes[keep], scores[keep]
                    if boxes.numel() == 0:
                        continue
                    boxes = boxes.clone()
                    if flip:  # undo while still in canvas coordinates
                        x1 = view_size - boxes[:, 2].clone()
                        x2 = view_size - boxes[:, 0].clone()
                        boxes[:, 0], boxes[:, 2] = x1, x2

                    rx, ry, px, py = metas[i]
                    slot = slots[i]
                    for conf in confs:
                        for view_nms in view_nmss:
                            bb, ss, ll = per_class_nms(
                                boxes, scores, num_classes=len(CLASSES),
                                conf_thresh=conf, iou_thresh=view_nms,
                                max_detections=args.max_detections, impl='torchvision')
                            if bb.numel() == 0:
                                continue
                            bb = bb.clone()
                            bb[:, 0::2] = (bb[:, 0::2] - px) / rx
                            bb[:, 1::2] = (bb[:, 1::2] - py) / ry
                            caches[(conf, view_nms)][slot].append(
                                torch.cat([bb, ss[:, None], ll[:, None].float()], 1).cpu())

    # Collapse each image's per-view chunks into one tensor: fusion concatenates
    # them anyway, and 1 tensor per image instead of 6 keeps the object count down.
    for key, per_image in caches.items():
        caches[key] = [torch.cat(v, 0) if v else torch.zeros(0, 6) for v in per_image]

    rows = sum(t.shape[0] for t in next(iter(caches.values())))
    print(f"cached {len(caches)} threshold pairs x {n} images x {n_views} views; "
          f"{rows} surviving boxes per pair "
          f"({rows * 6 * 4 * len(caches) / 1e6:.0f} MB total)", flush=True)
    return caches, hw, n_views


def fuse(boxes, scores, labels, iou_thresh, n_models, max_detections,
         agree_power, tight_power=0.0):
    """weighted_box_fusion with two extra re-ranking terms.

    ``agree_power`` is the exponent on the shipped ``hits / n_views`` factor.
    That factor is the only place TTA re-ranks anything, and mAP is a pure
    ranking metric, so its exponent is a free knob: ``1.0`` reproduces
    utils.nms.weighted_box_fusion exactly, ``0.0`` turns the demotion off.

    ``tight_power`` is new, and is the reason this is worth sweeping at all. A
    monotone rescaling of one class's scores cannot change that class's AP, so
    no amount of "calibration" helps - but *how much the views agree on where
    the box is* is information the score does not already contain. Views that
    place a box in the same rectangle have found a real, well-localised object;
    views that scatter have found an ambiguous one, and at IoU 0.5 an ambiguous
    box is the one that misses. The cluster's mean IoU to its own top box is
    exactly that spread, it is already computed for the clustering, and it
    re-ranks *within* a class. ``0.0`` disables it.

    FIXED: the mean used to include the seed box itself, and ``ious[i][i]`` is
    1.0 by construction. A one-view cluster therefore scored a perfect 1.0 and
    took no penalty, while a six-view cluster averaged in five real overlaps and
    came out around 0.75 - the factor rewarded exactly the boxes it was built to
    demote. The mean is now taken over the OTHER members only, and a singleton
    is left at 1.0 because it carries no spread information; ``agree`` already
    demotes it by ``(1/n_models) ** agree_power``. Any tight_power grid measured
    before this fix is void, not evidence against the idea.

    Everything else - clustering order, coordinate averaging, the cap - is
    unchanged.
    """
    if agree_power == 1.0 and tight_power == 0.0:
        return weighted_box_fusion([boxes], [scores], [labels], iou_thresh=iou_thresh,
                                   n_models=n_models, max_detections=max_detections)

    out_b, out_s, out_l = [], [], []
    for c in labels.unique():
        m = labels == c
        cb, cs = boxes[m], scores[m]
        order = cs.argsort(descending=True)
        cb, cs = cb[order], cs[order]

        areas = (cb[:, 2] - cb[:, 0]).clamp(min=0) * (cb[:, 3] - cb[:, 1]).clamp(min=0)
        lt = torch.max(cb[:, None, :2], cb[None, :, :2])
        rb = torch.min(cb[:, None, 2:], cb[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        ious = inter / (areas[:, None] + areas[None, :] - inter + 1e-7)

        used = torch.zeros(cb.shape[0], dtype=torch.bool)
        for i in range(cb.shape[0]):
            if used[i]:
                continue
            cluster = (ious[i] >= iou_thresh) & (~used)
            used |= cluster
            w = cs[cluster].unsqueeze(-1)
            out_b.append((cb[cluster] * w).sum(0) / w.sum().clamp(min=1e-7))
            agree = min(1.0, float(cluster.sum()) / n_models) ** agree_power
            if tight_power and int(cluster.sum()) > 1:
                others = cluster.clone()
                others[i] = False          # ious[i][i] == 1.0 would cancel the penalty
                agree *= float(ious[i][others].mean()) ** tight_power
            out_s.append(cs[cluster].mean() * agree)
            out_l.append(c)

    fb, fs, fl = torch.stack(out_b), torch.stack(out_s), torch.stack(out_l)
    if fs.numel() > max_detections:
        top = fs.topk(max_detections)[1]
        fb, fs, fl = fb[top], fs[top], fl[top]
    return fb, fs, fl


def build_predictions(cache, hw, ids, n_views, fuse_iou, max_det, agree_power=1.0,
                      tight_power=0.0):
    preds = []
    for packed, (oh, ow), iid in zip(cache, hw, ids):
        out = {'image_id': iid, 'boxes': []}
        if packed.shape[0]:
            fb, fs, fl = fuse(packed[:, :4], packed[:, 4], packed[:, 5].long(),
                              fuse_iou, n_views, max_det, agree_power, tight_power)
            for j in range(len(fb)):
                b = fb[j].tolist()
                x1 = max(0.0, min(b[0], ow - 1.0))
                y1 = max(0.0, min(b[1], oh - 1.0))
                x2 = max(x1 + 1.0, min(b[2], float(ow)))
                y2 = max(y1 + 1.0, min(b[3], float(oh)))
                out['boxes'].append({
                    'class': CLASSES[int(fl[j])],
                    'confidence': round(min(max(float(fs[j]), 0.0), 1.0), 5),
                    'bbox': [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]})
        preds.append(out)
    return preds


def main():
    args = parse_args()
    import evaluate_predictions as EV

    gt = json.load(open(args.ground_truth, encoding='utf-8'))
    if args.limit:
        keep = {i['id'] for i in gt['images'][:args.limit]}
        gt = {'classes': gt['classes'],
              'images': [i for i in gt['images'] if i['id'] in keep],
              'annotations': [a for a in gt['annotations'] if a['image_id'] in keep]}
    classes, image_info = EV.validate_ground_truth(gt)
    ids = [i['id'] for i in gt['images']]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, meta = load_model(args.model_path, device)
    size = args.img_size or int(meta.get('img_size', 640))
    mode = args.resize_mode or str(meta.get('resize_mode', 'letterbox'))
    print(f"strides={model.strides} img_size={size} resize={mode} device={device} "
          f"scales={args.tta_scales}", flush=True)

    confs = sorted({float(v) for v in args.conf_grid.split(',')} | {args.base_conf})
    view_nmss = sorted({float(v) for v in args.view_nms_grid.split(',')} | {args.base_view_nms})
    fuse_ious = sorted({float(v) for v in args.fuse_iou_grid.split(',')} | {args.base_fuse_iou})
    agree_powers = sorted({float(v) for v in args.agree_power_grid.split(',')} | {1.0})
    tight_powers = sorted({float(v) for v in args.tight_power_grid.split(',')} | {0.0})

    caches, hw, n_views = build_caches(model, gt['images'], args, size, mode, device,
                                       confs, view_nmss)
    del model
    torch.cuda.empty_cache()

    seen, results = {}, []

    def score(conf, view_nms, fuse_iou, agree_power, tight_power=0.0):
        key = (conf, view_nms, fuse_iou, agree_power, tight_power)
        if key in seen:
            return seen[key]
        preds = build_predictions(caches[(conf, view_nms)], hw, ids, n_views,
                                  fuse_iou, args.max_detections, agree_power,
                                  tight_power)
        norm = EV.normalize_predictions(preds, classes, image_info, 100, False)
        r = EV.evaluate(gt, norm, classes, 0.5)
        row = {'conf': conf, 'view_nms': view_nms, 'fuse_iou': fuse_iou,
               'agree_power': agree_power, 'tight_power': tight_power,
               'mAP@0.5': r['mAP@0.5'], 'npred': r['num_predictions'],
               'per_class': {k: v['ap'] for k, v in r['per_class'].items()}}
        results.append(row)
        seen[key] = row
        print(f"{conf:>7} {view_nms:>8} {fuse_iou:>8} {agree_power:>7} "
              f"{tight_power:>7} | {r['mAP@0.5']:>9.6f} "
              f"{r['num_predictions']:>8}", flush=True)
        return row

    print(f"\n{'conf':>7} {'viewNMS':>8} {'fuseIoU':>8} {'agrPow':>7} {'tightP':>7} | "
          f"{'mAP@0.5':>9} {'npred':>8}")
    print("-" * 64, flush=True)

    # Coordinate descent from the shipped defaults. A full product would need one
    # fusion pass over the split per cell; one axis at a time needs |a|+|b|+|c|+|d|.
    conf, view_nms, fuse_iou = args.base_conf, args.base_view_nms, args.base_fuse_iou
    agree = 1.0
    base = score(conf, view_nms, fuse_iou, agree)

    print("\n-- axis 1: fusion IoU --", flush=True)
    fuse_iou = max(((score(conf, view_nms, f, agree)['mAP@0.5'], f) for f in fuse_ious))[1]

    print("\n-- axis 2: per-view NMS --", flush=True)
    view_nms = max(((score(conf, v, fuse_iou, agree)['mAP@0.5'], v) for v in view_nmss))[1]

    print("\n-- axis 3: TTA agreement exponent --", flush=True)
    agree = max(((score(conf, view_nms, fuse_iou, g)['mAP@0.5'], g)
                 for g in agree_powers))[1]

    print("\n-- axis 4: TTA positional-agreement exponent --", flush=True)
    tight = max(((score(conf, view_nms, fuse_iou, agree, t)['mAP@0.5'], t)
                 for t in tight_powers))[1]

    print("\n-- axis 5: confidence floor --", flush=True)
    conf = max(((score(c, view_nms, fuse_iou, agree, tight)['mAP@0.5'], c)
                for c in confs))[1]

    best = max(results, key=lambda r: r['mAP@0.5'])
    delta = best['mAP@0.5'] - base['mAP@0.5']
    print(f"\nbaseline  conf {base['conf']}  view_nms {base['view_nms']}  "
          f"fuse_iou {base['fuse_iou']}  agree_power {base['agree_power']}  "
          f"tight_power {base['tight_power']}  ->  {base['mAP@0.5']:.6f}")
    print(f"best      conf {best['conf']}  view_nms {best['view_nms']}  "
          f"fuse_iou {best['fuse_iou']}  agree_power {best['agree_power']}  "
          f"tight_power {best['tight_power']}  ->  {best['mAP@0.5']:.6f}  ({delta:+.6f})")
    # 0.0090 is the measured paired bootstrap sd on this split; anything smaller
    # is a coin flip dressed up as a tuning result, so it does not justify moving
    # off the default.
    print("VERDICT:", "adopt" if delta > 0.0090 else
          "keep defaults (gain is inside the +/-0.009 noise band)")
    print("per-class:", {k: round(v, 4) for k, v in best['per_class'].items()})

    if args.output:
        json.dump({'baseline': base, 'best': best, 'delta': delta, 'grid': results},
                  open(args.output, 'w', encoding='utf-8'), indent=2)
        print(f"wrote {args.output}")


if __name__ == '__main__':
    main()
