import numpy as np

import albumentations as A

BBOX_PARAMS = dict(format='pascal_voc', label_fields=['class_labels'])

PAD_VALUE = 114


def cutout(image, boxes, labels, prob=0.0, num_holes=(1, 3), hole_frac=(0.04, 0.12),
           max_erased=0.6, rng=None):
    if prob <= 0.0 or rng is None or rng.random() >= prob:
        return image, boxes, labels
    h, w = image.shape[:2]
    image = image.copy()
    holes = []
    for _ in range(int(rng.integers(num_holes[0], num_holes[1] + 1))):
        hh = int(h * rng.uniform(*hole_frac))
        hw = int(w * rng.uniform(*hole_frac))
        if hh < 1 or hw < 1:
            continue
        y = int(rng.integers(0, max(h - hh, 1)))
        x = int(rng.integers(0, max(w - hw, 1)))
        image[y:y + hh, x:x + hw] = PAD_VALUE
        holes.append((x, y, x + hw, y + hh))
    if not holes or len(boxes) == 0:
        return image, boxes, labels
    keep = []
    for box in boxes:
        bx1, by1, bx2, by2 = (float(v) for v in box)
        area = max((bx2 - bx1) * (by2 - by1), 1e-6)
        mask = np.zeros((max(int(by2 - by1), 1), max(int(bx2 - bx1), 1)), dtype=bool)
        for hx1, hy1, hx2, hy2 in holes:
            ox1, oy1 = max(bx1, hx1) - bx1, max(by1, hy1) - by1
            ox2, oy2 = min(bx2, hx2) - bx1, min(by2, hy2) - by1
            if ox2 > ox1 and oy2 > oy1:
                mask[int(oy1):int(oy2), int(ox1):int(ox2)] = True
        erased = mask.sum() / max(mask.size, 1)
        keep.append(erased <= max_erased)
    if all(keep):
        return image, boxes, labels
    return (image,
            [b for b, k in zip(boxes, keep) if k],
            [l for l, k in zip(labels, keep) if k])


def get_train_transforms(img_size=640):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.06, 0.06), scale=(0.85, 1.15), rotate=(-8, 8),
                 border_mode=0, fill=114, fill_mask=0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=25, p=0.4),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.15),
        A.OneOf([
            A.GaussNoise(std_range=(0.01, 0.05), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.10),
    ], bbox_params=A.BboxParams(min_visibility=0.25, min_area=16, **BBOX_PARAMS))


def get_mosaic_transforms(img_size=640):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=25, val_shift_limit=20, p=0.3),
    ], bbox_params=A.BboxParams(min_visibility=0.25, min_area=16, **BBOX_PARAMS))


def get_val_transforms(img_size=640):
    return A.Compose([], bbox_params=A.BboxParams(min_visibility=0.0, **BBOX_PARAMS))
