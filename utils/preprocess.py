import cv2
import numpy as np
import torch

from utils.misc import IMAGENET_MEAN, IMAGENET_STD

PAD_VALUE = 114


def resize_and_pad(image, size, mode='letterbox', pad_value=PAD_VALUE):
    h, w = image.shape[:2]
    if mode == 'square':
        out = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        return out, (size / w, size / h, 0.0, 0.0)
    r = min(size / w, size / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    canvas = np.full((size, size, 3), pad_value, dtype=image.dtype)
    top, left = int(round(py)), int(round(px))
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, (r, r, float(left), float(top))


def apply_meta_to_boxes(boxes, meta):
    if len(boxes) == 0:
        return boxes
    rx, ry, px, py = meta
    out = np.asarray(boxes, dtype=np.float32).copy()
    out[:, 0::2] = out[:, 0::2] * rx + px
    out[:, 1::2] = out[:, 1::2] * ry + py
    return out


def invert_boxes(boxes, meta):
    if len(boxes) == 0:
        return boxes
    rx, ry, px, py = meta
    boxes = boxes.clone()
    boxes[:, 0::2] = (boxes[:, 0::2] - px) / rx
    boxes[:, 1::2] = (boxes[:, 1::2] - py) / ry
    return boxes


def to_normalized_tensor(image):
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return tensor.sub_(mean).div_(std)


def preprocess_bgr(img_bgr, size, mode='letterbox'):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    canvas, meta = resize_and_pad(rgb, size, mode=mode)
    return to_normalized_tensor(canvas), meta


def box_candidates(boxes_before, boxes_after, min_side=4.0, min_area_ratio=0.3,
                   max_aspect=20.0):
    if len(boxes_after) == 0:
        return np.zeros(0, dtype=bool)
    b0 = np.asarray(boxes_before, dtype=np.float32)
    b1 = np.asarray(boxes_after, dtype=np.float32)
    w0 = np.maximum(b0[:, 2] - b0[:, 0], 1e-6)
    h0 = np.maximum(b0[:, 3] - b0[:, 1], 1e-6)
    w1 = b1[:, 2] - b1[:, 0]
    h1 = b1[:, 3] - b1[:, 1]
    aspect = np.maximum(w1 / np.maximum(h1, 1e-6), h1 / np.maximum(w1, 1e-6))
    area_ratio = (w1 * h1) / (w0 * h0)
    return (w1 > min_side) & (h1 > min_side) & (area_ratio > min_area_ratio) & (aspect < max_aspect)
