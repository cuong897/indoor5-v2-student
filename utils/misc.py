import torch

CLASSES = ["bottle", "cup", "chair", "laptop", "backpack"]
NUM_CLASSES = 5
IMG_SIZE = 640
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ALL_STRIDES = [4, 8, 16, 32]
STRIDES = ALL_STRIDES


def make_anchors(predictions, strides, device=None, dtype=torch.float32):
    pts, strd = [], []
    device = device or predictions[0].device
    for pred, stride in zip(predictions, strides):
        h, w = pred.shape[1], pred.shape[2]
        sy = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
        sx = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
        gy, gx = torch.meshgrid(sy, sx, indexing='ij')
        pts.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
        strd.append(torch.full((h * w, 1), float(stride), device=device, dtype=dtype))
    return torch.cat(pts, 0), torch.cat(strd, 0)


def dist2bbox(distance, anchor_points):
    lt, rb = distance.chunk(2, dim=-1)
    return torch.cat((anchor_points - lt, anchor_points + rb), dim=-1)


def bbox2dist(bboxes, anchor_points):
    x1y1, x2y2 = bboxes.chunk(2, dim=-1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), dim=-1)


def compute_iou(boxes1, boxes2, eps=1e-7):
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    return (inter / (area1 + area2 - inter + eps)).clamp(min=0.0, max=1.0)


def bbox_iou_batch(boxes1, boxes2, eps=1e-7):
    a1, a2 = boxes1.chunk(2, -1)
    b1, b2 = boxes2.chunk(2, -1)
    inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp(min=0).prod(-1)
    area_a = (a2 - a1).clamp(min=0).prod(-1)
    area_b = (b2 - b1).clamp(min=0).prod(-1)
    return inter / (area_a + area_b - inter + eps)


def compute_iou_matrix(boxes1, boxes2, eps=1e-7):
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    return (inter / (area1[:, None] + area2 - inter + eps)).clamp(min=0.0, max=1.0)


def xyxy_to_cxcywh(boxes):
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return torch.stack([cx, cy, boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], dim=1)


def cxcywh_to_xyxy(boxes):
    return torch.stack([
        boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
        boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2,
    ], dim=1)


def clip_boxes(boxes, max_w, max_h=None):
    if max_h is None:
        max_h = max_w
    if len(boxes) == 0:
        return boxes
    boxes[:, 0] = boxes[:, 0].clamp(min=0.0, max=float(max_w) - 1.0)
    boxes[:, 1] = boxes[:, 1].clamp(min=0.0, max=float(max_h) - 1.0)
    boxes[:, 2] = torch.max(boxes[:, 0] + 1.0, boxes[:, 2].clamp(max=float(max_w)))
    boxes[:, 3] = torch.max(boxes[:, 1] + 1.0, boxes[:, 3].clamp(max=float(max_h)))
    return boxes
