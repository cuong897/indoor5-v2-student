"""Grid-search the confidence / NMS thresholds against a labelled split.

The optimal NMS IoU is a property of a particular checkpoint, not a universal
constant: a model whose errors are duplicate boxes wants a loose threshold, one
whose errors are background false positives wants a tight one. Re-run this after
every training run instead of trusting the default.

    python tune_postprocess.py \
        --ground_truth public/annotations/val.json \
        --image_dir public/val/images

One forward pass over the split is cached, then every configuration is scored
offline, so the sweep costs about as much as a single evaluation.
"""

import argparse
import itertools
import json
import os
import sys

import cv2
import torch
from tqdm import tqdm

# A host may expose far more cores than are actually allocated; OpenCV then
# spawns one OpenMP thread per visible core for every resize, and the thread
# scheduling costs far more than the work. utils/dataset.py does the same.
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'public', 'tools'))

from utils.detector import SimpleDetector, infer_arch_from_state_dict
from utils.misc import CLASSES, clip_boxes
from utils.nms import decode_all_predictions, per_class_nms
from utils.preprocess import preprocess_bgr

# A host can expose far more cores than this process can actually use (a rented
# box reported 255). Torch then dispatches every CPU op across all of them, and
# for the small tensors in the preprocessing path the thread hand-off costs ~300x
# the work itself. Training never hit this: DataLoader workers force 1 thread.
torch.set_num_threads(min(8, os.cpu_count() or 8))
cv2.setNumThreads(0)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ground_truth', default='./public/annotations/val.json')
    p.add_argument('--image_dir', default='./public/val/images')
    p.add_argument('--model_path', default='./models/best.pth')
    p.add_argument('--img_size', type=int, default=0)
    p.add_argument('--resize_mode', default='')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--limit', type=int, default=0, help='Use only the first N images')
    p.add_argument('--conf_grid', default='0.05,0.02,0.01,0.005')
    p.add_argument('--nms_grid', default='0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70')
    p.add_argument('--output', default='')
    return p.parse_args()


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

    ckpt = torch.load(args.model_path, map_location='cpu', weights_only=True)
    meta = {}
    if isinstance(ckpt, dict) and not any(torch.is_tensor(v) for v in ckpt.values()):
        meta = {k: v for k, v in ckpt.items() if not k.endswith('state_dict')}
        state = ckpt.get('model_state_dict') or ckpt.get('ema_state_dict')
    else:
        state = ckpt

    levels, num_convs, use_obj, backbone = infer_arch_from_state_dict(state)
    if 'levels' in meta:
        levels = tuple(int(v) for v in meta['levels'])
    size = args.img_size or int(meta.get('img_size', 640))
    mode = args.resize_mode or str(meta.get('resize_mode', 'letterbox'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleDetector(num_classes=len(CLASSES), pretrained_backbone=False,
                           levels=levels, num_convs=num_convs, use_obj=use_obj,
                           backbone=backbone)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    print(f"strides={model.strides} img_size={size} resize={mode} device={device}")

    cache = []
    infos = gt['images']
    with torch.no_grad():
        for start in tqdm(range(0, len(infos), args.batch_size), desc="forward"):
            chunk = infos[start:start + args.batch_size]
            tensors, metas, ids, sizes = [], [], [], []
            for info in chunk:
                img = cv2.imread(os.path.join(args.image_dir, info['id']))
                if img is None:
                    continue
                t, m = preprocess_bgr(img, size, mode=mode)
                tensors.append(t)
                metas.append(m)
                ids.append(info['id'])
                sizes.append((info['height'], info['width']))
            if not tensors:
                continue
            decoded = decode_all_predictions(model(torch.stack(tensors).to(device)),
                                             model.strides, size, num_classes=len(CLASSES))
            for dec, m, i, sz in zip(decoded, metas, ids, sizes):
                keep = dec['scores'].max(1).values > 0.004
                cache.append((dec['boxes'][keep].cpu(), dec['scores'][keep].cpu(), m, sz, i))

    def build(conf, nms_thr):
        preds = []
        for boxes, scores, m, (oh, ow), iid in cache:
            bb, ss, ll = per_class_nms(boxes, scores, num_classes=len(CLASSES),
                                       conf_thresh=conf, iou_thresh=nms_thr,
                                       max_detections=100, impl='torchvision')
            entry = {'image_id': iid, 'boxes': []}
            if len(bb):
                rx, ry, px, py = m
                bb = bb.clone()
                bb[:, 0::2] = (bb[:, 0::2] - px) / rx
                bb[:, 1::2] = (bb[:, 1::2] - py) / ry
                bb = clip_boxes(bb, ow, oh)
                for j in range(len(bb)):
                    x1, y1, x2, y2 = bb[j].tolist()
                    x1 = max(0.0, min(x1, ow - 1.0))
                    y1 = max(0.0, min(y1, oh - 1.0))
                    x2 = max(x1 + 1.0, min(x2, float(ow)))
                    y2 = max(y1 + 1.0, min(y2, float(oh)))
                    entry['boxes'].append({'class': CLASSES[int(ll[j])],
                                           'confidence': round(float(ss[j]), 5),
                                           'bbox': [round(x1, 3), round(y1, 3),
                                                    round(x2, 3), round(y2, 3)]})
            preds.append(entry)
        return preds

    confs = [float(v) for v in args.conf_grid.split(',')]
    nmss = [float(v) for v in args.nms_grid.split(',')]

    print(f"\n{'conf':>7} {'nms':>6} | {'mAP@0.5':>9} {'npred':>8}")
    print("-" * 36)
    results, best = [], (0.0, None, None, None)
    for conf, nms_thr in itertools.product(confs, nmss):
        norm = EV.normalize_predictions(build(conf, nms_thr), classes, image_info, 100, False)
        r = EV.evaluate(gt, norm, classes, 0.5)
        results.append({'conf': conf, 'nms': nms_thr, 'mAP@0.5': r['mAP@0.5'],
                        'per_class': {k: v['ap'] for k, v in r['per_class'].items()}})
        print(f"{conf:>7} {nms_thr:>6} | {r['mAP@0.5']:>9.4f} {r['num_predictions']:>8}")
        if r['mAP@0.5'] > best[0]:
            best = (r['mAP@0.5'], conf, nms_thr, results[-1]['per_class'])

    print(f"\nBEST mAP@0.5 = {best[0]:.4f}  ->  --conf_thresh {best[1]} --nms_thresh {best[2]}")
    print("per-class:", {k: round(v, 4) for k, v in best[3].items()})
    if args.output:
        json.dump({'best': {'mAP@0.5': best[0], 'conf_thresh': best[1], 'nms_thresh': best[2]},
                   'grid': results}, open(args.output, 'w', encoding='utf-8'), indent=2)
        print(f"wrote {args.output}")


if __name__ == '__main__':
    main()
