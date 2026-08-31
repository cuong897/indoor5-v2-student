import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.augmentations import (get_train_transforms, get_val_transforms,
                                 get_mosaic_transforms, cutout)
from utils.misc import IMG_SIZE, CLASSES
from utils.preprocess import (resize_and_pad, apply_meta_to_boxes, to_normalized_tensor,
                              box_candidates, PAD_VALUE)

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}


class DetectionDataset(Dataset):

    def __init__(self, annotation_path, image_dir, img_size=IMG_SIZE, is_train=True,
                 cache_in_ram=False, mosaic_prob=1.0, resize_mode='letterbox',
                 cutout_prob=0.0):
        self.image_dir = image_dir
        self.img_size = img_size
        self.is_train = is_train
        self.cache_in_ram = cache_in_ram
        self.resize_mode = resize_mode
        self.mosaic_prob = mosaic_prob if is_train else 0.0
        self.use_mosaic = self.mosaic_prob > 0.0
        self.cutout_prob = cutout_prob if is_train else 0.0
        self.transforms = get_train_transforms(img_size) if is_train else get_val_transforms(img_size)
        self.mosaic_transforms = get_mosaic_transforms(img_size) if is_train else None
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.images = data.get('images', [])
        self.annotations = {img['id']: [] for img in self.images}
        for ann in data.get('annotations', []):
            if ann['image_id'] in self.annotations:
                self.annotations[ann['image_id']].append(ann)
        self.cached = {}
        if self.cache_in_ram:
            split = "Train" if is_train else "Val"
            print(f"[{split}] Caching {len(self.images)} encoded images in RAM...")
            for info in self.images:
                path = os.path.join(self.image_dir, info['id'])
                try:
                    with open(path, 'rb') as f:
                        self.cached[info['id']] = np.frombuffer(f.read(), dtype=np.uint8)
                except OSError:
                    pass
            mb = sum(a.nbytes for a in self.cached.values()) / 1e6
            print(f"[{split}] Cached {len(self.cached)} images ({mb:.0f} MB).")

    def set_mosaic(self, enable):
        self.use_mosaic = bool(enable) and self.is_train

    def __len__(self):
        return len(self.images)

    def _load(self, idx):
        info = self.images[idx]
        img_id = info['id']
        if img_id in self.cached:
            image = cv2.imdecode(self.cached[img_id], cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(os.path.join(self.image_dir, img_id))
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {img_id}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes, labels = [], []
        for ann in self.annotations[img_id]:
            bbox = ann.get('bbox')
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(CLASS_TO_IDX[ann['class']])
        return image, boxes, labels, img_id

    def _load_mosaic(self, idx):
        s = self.img_size
        indices = [idx] + random.choices(range(len(self.images)), k=3)
        xc = int(random.uniform(s * 0.5, s * 1.5))
        yc = int(random.uniform(s * 0.5, s * 1.5))
        canvas = np.full((s * 2, s * 2, 3), PAD_VALUE, dtype=np.uint8)
        raw_boxes, clipped_boxes, out_labels = [], [], []
        for i, index in enumerate(indices):
            img, boxes, labels, _ = self._load(index)
            h, w = img.shape[:2]
            r = s / max(h, w)
            if r != 1:
                img = cv2.resize(img, (max(1, int(w * r)), max(1, int(h * r))),
                                 interpolation=cv2.INTER_LINEAR)
            h, w = img.shape[:2]
            if i == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
            if x2a <= x1a or y2a <= y1a:
                continue
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            padw, padh = x1a - x1b, y1a - y1b
            for bbox, label in zip(boxes, labels):
                b = [bbox[0] * r + padw, bbox[1] * r + padh,
                     bbox[2] * r + padw, bbox[3] * r + padh]
                raw_boxes.append(b)
                clipped_boxes.append([
                    min(max(b[0], 0.0), s * 2.0), min(max(b[1], 0.0), s * 2.0),
                    min(max(b[2], 0.0), s * 2.0), min(max(b[3], 0.0), s * 2.0)])
                out_labels.append(label)
        canvas = cv2.resize(canvas, (s, s), interpolation=cv2.INTER_LINEAR)
        if not clipped_boxes:
            return canvas, [], []
        raw = np.asarray(raw_boxes, dtype=np.float32) * 0.5
        clipped = np.asarray(clipped_boxes, dtype=np.float32) * 0.5
        keep = box_candidates(raw, clipped)
        return canvas, clipped[keep].tolist(), [l for l, k in zip(out_labels, keep) if k]

    def __getitem__(self, idx):
        mosaic = self.use_mosaic and random.random() < self.mosaic_prob
        if mosaic:
            image, boxes, labels = self._load_mosaic(idx)
            img_id = self.images[idx]['id']
            pipeline = self.mosaic_transforms
            source_meta = None
        else:
            image, boxes, labels, img_id = self._load(idx)
            pipeline = self.transforms
            source_meta = 'resize'
        out = pipeline(image=image, bboxes=boxes, class_labels=labels)
        image, boxes, labels = out['image'], out['bboxes'], out['class_labels']
        if self.cutout_prob > 0.0:
            image, boxes, labels = cutout(
                image, list(boxes), list(labels), prob=self.cutout_prob,
                rng=np.random.default_rng(random.getrandbits(63)))
        orig_h, orig_w = image.shape[:2]
        if source_meta is None:
            meta = (1.0, 1.0, 0.0, 0.0)
        else:
            image, meta = resize_and_pad(image, self.img_size, mode=self.resize_mode)
        if len(boxes):
            boxes = apply_meta_to_boxes(np.asarray(boxes, dtype=np.float32), meta)
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, self.img_size)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, self.img_size)
            wh_ok = ((boxes[:, 2] - boxes[:, 0]) > 1.0) & ((boxes[:, 3] - boxes[:, 1]) > 1.0)
            boxes, labels = boxes[wh_ok], [l for l, k in zip(labels, wh_ok) if k]
        if len(boxes):
            boxes_t = torch.as_tensor(np.asarray(boxes, dtype=np.float32))
            labels_t = torch.as_tensor(np.asarray(labels, dtype=np.int64))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
        return to_normalized_tensor(image), {
            'boxes': boxes_t,
            'labels': labels_t,
            'image_id': str(img_id),
            'orig_size': (int(orig_h), int(orig_w)),
            'meta': tuple(float(v) for v in meta),
        }


def collate_fn(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]
