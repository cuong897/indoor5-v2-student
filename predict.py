import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request

import cv2
import torch
from tqdm import tqdm

from utils.detector import SimpleDetector, infer_arch_from_state_dict
from utils.misc import CLASSES
from utils.nms import decode_all_predictions, per_class_nms, weighted_box_fusion
from utils.preprocess import preprocess_bgr

torch.set_num_threads(min(8, os.cpu_count() or 8))
cv2.setNumThreads(0)

MODEL_URL = os.environ.get(
    'MODEL_URL',
    'https://github.com/cuong897/indoor5-detector/releases/download/v1.0/best.pth')

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
TORCH_MAGIC = b'PK\x03\x04'


def parse_args():
    p = argparse.ArgumentParser(description="Indoor-5 object detection inference")
    p.add_argument('--image_dir', type=str, required=True)
    p.add_argument('--output', type=str, default='predictions.json')
    p.add_argument('--model_path', type=str, default='./models/best.pth')
    p.add_argument('--model_url', type=str, default=MODEL_URL)
    p.add_argument('--img_size', type=int, default=0, help='0 = use the checkpoint value')
    p.add_argument('--resize_mode', type=str, default='', choices=['', 'letterbox', 'square'])
    p.add_argument('--conf_thresh', type=float, default=0.01)
    p.add_argument('--nms_thresh', type=float, default=0.45)
    p.add_argument('--fuse_iou', type=float, default=0.60, help='IoU for clustering boxes across TTA views (TTA only)')
    p.add_argument('--agree_power', type=float, default=0.75, help='Exponent on the TTA agreement factor; 1.0 = full demotion')
    p.add_argument('--max_detections', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--no_tta', action='store_true', help='Score a single view instead of fusing flip + 5 scales')
    p.add_argument('--tta_scales', type=str, default='1.0,0.6,0.8,1.25,1.5')
    p.add_argument('--nms_impl', type=str, default='greedy', choices=['greedy', 'torchvision'])
    p.add_argument('--device', type=str, default='')
    return p.parse_args()


def download_weights(path, url):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    print(f"Weights not found at {path}; downloading from {url}", flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    fd, tmp = tempfile.mkstemp(dir=directory, suffix='.part')
    os.close(fd)
    try:
        with urllib.request.urlopen(request, timeout=300) as response, open(tmp, 'wb') as out:
            shutil.copyfileobj(response, out)
        size = os.path.getsize(tmp)
        with open(tmp, 'rb') as f:
            magic = f.read(4)
        if magic != TORCH_MAGIC:
            raise RuntimeError(
                f"downloaded {size} bytes but the file is not a PyTorch checkpoint "
                f"(magic {magic!r}). The URL most likely served an HTML page - use a "
                f"direct-download link such as a GitHub release asset.")
        os.replace(tmp, path)
        print(f"Downloaded {size / 1e6:.1f} MB to {path}", flush=True)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_model(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    meta = {}
    if isinstance(ckpt, dict) and not any(torch.is_tensor(v) for v in ckpt.values()):
        meta = {k: v for k, v in ckpt.items() if not k.endswith('state_dict')}
        state = ckpt.get('model_state_dict') or ckpt.get('ema_state_dict')
        if state is None:
            raise RuntimeError(f"No weights found in {path}")
    else:
        state = ckpt
    levels, num_convs, use_obj, backbone = infer_arch_from_state_dict(state)
    if 'levels' in meta:
        levels = tuple(int(v) for v in meta['levels'])
    model = SimpleDetector(num_classes=len(CLASSES), pretrained_backbone=False,
                           levels=levels, num_convs=num_convs, use_obj=use_obj,
                           backbone=backbone)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"Loaded with {len(missing)} missing / {len(unexpected)} unexpected tensors.")
    return model.to(device).eval(), meta


@torch.no_grad()
def detect_batch(model, images_bgr, size, resize_mode, args, device):
    scales = [1.0]
    flips = [False]
    if not args.no_tta:
        scales = [float(s) for s in args.tta_scales.split(',') if s.strip()]
        flips = [False, True]
    per_image = [([], [], []) for _ in images_bgr]
    n_views = len(scales) * len(flips)
    for scale in scales:
        view_size = max(64, int(round(size * scale / 32)) * 32)
        tensors, metas = [], []
        for img in images_bgr:
            tensor, meta = preprocess_bgr(img, view_size, mode=resize_mode)
            tensors.append(tensor)
            metas.append(meta)
        batch = torch.stack(tensors).to(device)
        for flip in flips:
            inp = torch.flip(batch, dims=[3]) if flip else batch
            decoded = decode_all_predictions(model(inp), model.strides, view_size,
                                             num_classes=len(CLASSES))
            for i, dec in enumerate(decoded):
                boxes, scores, labels = per_class_nms(
                    dec['boxes'], dec['scores'], num_classes=len(CLASSES),
                    conf_thresh=args.conf_thresh, iou_thresh=args.nms_thresh,
                    max_detections=args.max_detections, impl=args.nms_impl)
                if boxes.numel() == 0:
                    continue
                if flip:
                    x1 = view_size - boxes[:, 2].clone()
                    x2 = view_size - boxes[:, 0].clone()
                    boxes[:, 0], boxes[:, 2] = x1, x2
                rx, ry, px, py = metas[i]
                boxes[:, 0::2] = (boxes[:, 0::2] - px) / rx
                boxes[:, 1::2] = (boxes[:, 1::2] - py) / ry
                per_image[i][0].append(boxes)
                per_image[i][1].append(scores)
                per_image[i][2].append(labels)
    out = []
    for boxes_list, scores_list, labels_list in per_image:
        if not boxes_list:
            out.append((torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long)))
        elif n_views == 1:
            out.append((boxes_list[0], scores_list[0], labels_list[0]))
        else:
            out.append(weighted_box_fusion(boxes_list, scores_list, labels_list,
                                           iou_thresh=args.fuse_iou, n_models=n_views,
                                           max_detections=args.max_detections,
                                           agree_power=args.agree_power))
    return out


def main():
    args = parse_args()
    if not os.path.isdir(args.image_dir):
        print(f"ERROR: --image_dir is not a directory: {args.image_dir}", file=sys.stderr)
        raise SystemExit(2)
    if not os.path.exists(args.model_path):
        try:
            download_weights(args.model_path, args.model_url)
        except Exception as exc:
            print(f"ERROR: could not obtain model weights: {exc}", file=sys.stderr)
            print("Set --model_path to a local checkpoint or --model_url / $MODEL_URL "
                  "to a direct-download link.", file=sys.stderr)
            return 1
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(args.model_path, device)
    size = args.img_size or int(meta.get('img_size', 640))
    resize_mode = args.resize_mode or str(meta.get('resize_mode', 'letterbox'))
    print(f"Model: strides={model.strides}  img_size={size}  resize={resize_mode}  "
          f"device={device}  tta={not args.no_tta}")
    files = sorted(f for f in os.listdir(args.image_dir)
                   if os.path.isfile(os.path.join(args.image_dir, f))
                   and f.lower().endswith(IMAGE_EXTS))
    print(f"Found {len(files)} images in {args.image_dir}")
    predictions = []
    for start in tqdm(range(0, len(files), args.batch_size), desc="Predicting"):
        chunk = files[start:start + args.batch_size]
        images, ids, sizes = [], [], []
        for name in chunk:
            img = cv2.imread(os.path.join(args.image_dir, name))
            if img is None:
                predictions.append({'image_id': name, 'boxes': []})
                continue
            images.append(img)
            ids.append(name)
            sizes.append(img.shape[:2])
        if not images:
            continue
        for name, (orig_h, orig_w), (boxes, scores, labels) in zip(
                ids, sizes, detect_batch(model, images, size, resize_mode, args, device)):
            entry = {'image_id': name, 'boxes': []}
            for j in range(len(boxes)):
                b = boxes[j].tolist()
                x1 = max(0.0, min(b[0], orig_w - 1.0))
                y1 = max(0.0, min(b[1], orig_h - 1.0))
                x2 = max(x1 + 1.0, min(b[2], float(orig_w)))
                y2 = max(y1 + 1.0, min(b[3], float(orig_h)))
                entry['boxes'].append({
                    'class': CLASSES[int(labels[j])],
                    'confidence': round(min(max(float(scores[j]), 0.0), 1.0), 5),
                    'bbox': [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                })
            predictions.append(entry)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False)
    total = sum(len(p['boxes']) for p in predictions)
    print(f"Wrote {len(predictions)} image entries ({total} boxes) to {args.output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
