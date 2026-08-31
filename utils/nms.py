import torch

from utils.misc import NUM_CLASSES, clip_boxes


def decode_all_predictions(predictions, strides, img_size, num_classes=NUM_CLASSES):
    all_boxes, all_scores = [], []
    for pred, stride in zip(predictions, strides):
        B, H, W, C = pred.shape
        has_obj = (C == 5 + num_classes)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=pred.device, dtype=pred.dtype),
            torch.arange(W, device=pred.device, dtype=pred.dtype),
            indexing='ij')
        cell_cx = (grid_x.unsqueeze(0) + 0.5) * stride
        cell_cy = (grid_y.unsqueeze(0) + 0.5) * stride
        x1 = cell_cx - pred[..., 0] * stride
        y1 = cell_cy - pred[..., 1] * stride
        x2 = cell_cx + pred[..., 2] * stride
        y2 = cell_cy + pred[..., 3] * stride
        boxes = torch.stack([x1, y1, x2, y2], dim=-1).reshape(B, -1, 4)
        cls_score = torch.sigmoid(pred[..., -num_classes:])
        if has_obj:
            cls_score = cls_score * torch.sigmoid(pred[..., 4:5])
        scores = cls_score.reshape(B, -1, num_classes)
        all_boxes.append(boxes)
        all_scores.append(scores)
    boxes = torch.cat(all_boxes, dim=1).float()
    scores = torch.cat(all_scores, dim=1).float()
    boxes[..., 0::2] = boxes[..., 0::2].clamp(0.0, float(img_size))
    boxes[..., 1::2] = boxes[..., 1::2].clamp(0.0, float(img_size))
    return [{'boxes': boxes[i], 'scores': scores[i]} for i in range(boxes.shape[0])]


def nms_greedy(boxes, scores, iou_thresh, max_keep=100):
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    device = boxes.device
    order = scores.argsort(descending=True)
    b = boxes[order].cpu()
    order = order.cpu()
    areas = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    alive = torch.ones(b.shape[0], dtype=torch.bool)
    keep = []
    for i in range(b.shape[0]):
        if not alive[i]:
            continue
        keep.append(order[i])
        if len(keep) >= max_keep:
            break
        lt = torch.max(b[i, :2], b[:, :2])
        rb = torch.min(b[i, 2:], b[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        alive &= (inter / (areas[i] + areas - inter + 1e-7)) <= iou_thresh
    if not keep:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.stack(keep).to(device)


def _nms(boxes, scores, iou_thresh, max_keep, impl):
    if impl == 'torchvision':
        import torchvision.ops as ops
        return ops.nms(boxes, scores, iou_thresh)[:max_keep]
    return nms_greedy(boxes, scores, iou_thresh, max_keep=max_keep)


def per_class_nms(boxes, scores, num_classes=NUM_CLASSES, conf_thresh=0.01,
                  iou_thresh=0.6, max_pre_nms=1000, max_detections=100,
                  min_size=2.0, max_aspect=25.0, impl='greedy'):
    device = boxes.device
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    ratio = torch.maximum(w / h.clamp(min=1e-6), h / w.clamp(min=1e-6))
    valid_box = (w >= min_size) & (h >= min_size) & (ratio <= max_aspect)
    keep_boxes, keep_scores, keep_labels = [], [], []
    for c in range(num_classes):
        mask = (scores[:, c] > conf_thresh) & valid_box
        if not bool(mask.any()):
            continue
        c_boxes = boxes[mask]
        c_scores = scores[mask, c]
        if c_scores.numel() > max_pre_nms:
            topk = c_scores.topk(max_pre_nms)[1]
            c_boxes, c_scores = c_boxes[topk], c_scores[topk]
        idx = _nms(c_boxes, c_scores, iou_thresh, max_detections, impl)
        if idx.numel():
            keep_boxes.append(c_boxes[idx])
            keep_scores.append(c_scores[idx])
            keep_labels.append(torch.full((idx.numel(),), c, dtype=torch.long, device=device))
    if not keep_boxes:
        return (torch.zeros(0, 4, device=device),
                torch.zeros(0, device=device),
                torch.zeros(0, dtype=torch.long, device=device))
    out_boxes = torch.cat(keep_boxes, 0)
    out_scores = torch.cat(keep_scores, 0)
    out_labels = torch.cat(keep_labels, 0)
    if out_scores.numel() > max_detections:
        top = out_scores.topk(max_detections)[1]
        out_boxes, out_scores, out_labels = out_boxes[top], out_scores[top], out_labels[top]
    return out_boxes, out_scores, out_labels


def post_process(predictions, strides, img_size, orig_sizes, metas=None, conf_thresh=0.01,
                 nms_thresh=0.6, num_classes=NUM_CLASSES, max_detections=100,
                 impl='greedy'):
    decoded = decode_all_predictions(predictions, strides, img_size, num_classes)
    results = []
    for bi, dec in enumerate(decoded):
        boxes, scores, labels = per_class_nms(
            dec['boxes'], dec['scores'], num_classes=num_classes,
            conf_thresh=conf_thresh, iou_thresh=nms_thresh,
            max_detections=max_detections, impl=impl)
        orig_h, orig_w = orig_sizes[bi]
        if len(boxes) > 0:
            boxes = boxes.clone()
            if metas is not None:
                rx, ry, px, py = (float(v) for v in metas[bi])
                boxes[:, 0::2] = (boxes[:, 0::2] - px) / rx
                boxes[:, 1::2] = (boxes[:, 1::2] - py) / ry
            else:
                boxes[:, 0::2] *= orig_w / float(img_size)
                boxes[:, 1::2] *= orig_h / float(img_size)
            boxes = clip_boxes(boxes, orig_w, orig_h)
        results.append({'boxes': boxes, 'scores': scores, 'labels': labels})
    return results


def weighted_box_fusion(boxes_list, scores_list, labels_list, iou_thresh=0.6,
                        n_models=1, max_detections=100, agree_power=1.0):
    if not boxes_list:
        return (torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long))
    boxes = torch.cat(boxes_list, 0)
    scores = torch.cat(scores_list, 0)
    labels = torch.cat(labels_list, 0)
    if boxes.numel() == 0:
        return boxes, scores, labels
    device = boxes.device
    boxes, scores, labels = boxes.cpu(), scores.cpu(), labels.cpu()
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
            agree = min(1.0, float(cluster.sum()) / n_models)
            out_s.append(cs[cluster].mean() * (agree ** agree_power if agree_power != 1.0
                                               else agree))
            out_l.append(c)
    fused_b = torch.stack(out_b)
    fused_s = torch.stack(out_s)
    fused_l = torch.stack(out_l)
    if fused_s.numel() > max_detections:
        top = fused_s.topk(max_detections)[1]
        fused_b, fused_s, fused_l = fused_b[top], fused_s[top], fused_l[top]
    return fused_b.to(device), fused_s.to(device), fused_l.to(device)
