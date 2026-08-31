import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.misc import NUM_CLASSES, STRIDES, make_anchors, dist2bbox, bbox_iou_batch


def compute_ciou_loss(pred_boxes, target_boxes, eps=1e-7):
    x1_p, y1_p, x2_p, y2_p = pred_boxes.unbind(-1)
    x1_g, y1_g, x2_g, y2_g = target_boxes.unbind(-1)
    w_p = (x2_p - x1_p).clamp(min=eps)
    h_p = (y2_p - y1_p).clamp(min=eps)
    w_g = (x2_g - x1_g).clamp(min=eps)
    h_g = (y2_g - y1_g).clamp(min=eps)
    inter = ((torch.min(x2_p, x2_g) - torch.max(x1_p, x1_g)).clamp(min=0)
             * (torch.min(y2_p, y2_g) - torch.max(y1_p, y1_g)).clamp(min=0))
    union = w_p * h_p + w_g * h_g - inter + eps
    iou = inter / union
    cw = (torch.max(x2_p, x2_g) - torch.min(x1_p, x1_g)).clamp(min=0)
    ch = (torch.max(y2_p, y2_g) - torch.min(y1_p, y1_g)).clamp(min=0)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = (((x1_g + x2_g) - (x1_p + x2_p)) ** 2
            + ((y1_g + y2_g) - (y1_p + y2_p)) ** 2) / 4.0
    v = (4.0 / (math.pi ** 2)) * (torch.atan(w_g / h_g) - torch.atan(w_p / h_p)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    return 1.0 - (iou - rho2 / c2 - alpha * v)


def varifocal_loss(pred_logits, target_scores, alpha=0.75, gamma=2.0):
    p = pred_logits.detach().sigmoid()
    pos = target_scores > 0
    weight = torch.where(pos, target_scores, alpha * p.pow(gamma))
    ce = F.binary_cross_entropy_with_logits(
        pred_logits.float(), target_scores.float(), reduction='none')
    return (ce * weight).sum()


def soft_bce_loss(pred_logits, target_scores):
    return F.binary_cross_entropy_with_logits(
        pred_logits.float(), target_scores.float(), reduction='none').sum()


def select_candidates_in_gts(xy_centers, gt_bboxes, eps=1e-9):
    bs, n_max = gt_bboxes.shape[:2]
    lt, rb = gt_bboxes.reshape(-1, 1, 4).chunk(2, dim=2)
    deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2)
    return deltas.amin(dim=2).gt_(eps).reshape(bs, n_max, -1)


def select_highest_overlaps(mask_pos, overlaps, n_max):
    fg_mask = mask_pos.sum(dim=-2)
    if fg_mask.max() > 1:
        multi = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max, -1)
        best_idx = overlaps.argmax(dim=1)
        is_best = torch.zeros_like(mask_pos)
        is_best.scatter_(1, best_idx.unsqueeze(1), 1)
        mask_pos = torch.where(multi, is_best, mask_pos)
        fg_mask = mask_pos.sum(dim=-2)
    return mask_pos.argmax(dim=-2), fg_mask, mask_pos


class TaskAlignedAssigner(nn.Module):

    def __init__(self, topk=10, num_classes=NUM_CLASSES, alpha=0.5, beta=6.0, eps=1e-9):
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt,
                n_finest=None):
        bs, n_anchors, nc = pd_scores.shape
        n_max = gt_bboxes.shape[1]
        if n_max == 0:
            return (torch.zeros_like(pd_bboxes),
                    torch.zeros_like(pd_scores),
                    torch.zeros(bs, n_anchors, dtype=torch.bool, device=pd_scores.device))
        pd_scores = pd_scores.float()
        pd_bboxes = pd_bboxes.float()
        mask_in_gts = select_candidates_in_gts(anc_points, gt_bboxes).float()
        mask_in_gts = self._rescue_empty_gts(mask_in_gts, anc_points, gt_bboxes,
                                             mask_gt, n_finest)
        mask_valid = mask_in_gts * mask_gt
        align_metric, overlaps = self._box_metrics(pd_scores, pd_bboxes, gt_labels,
                                                   gt_bboxes, mask_valid.bool())
        topk_mask = mask_gt.expand(-1, -1, self.topk).bool()
        mask_pos = self._select_topk(align_metric, topk_mask) * mask_valid
        target_gt_idx, fg_mask, mask_pos = select_highest_overlaps(mask_pos, overlaps, n_max)
        target_bboxes, target_scores = self._targets(gt_labels, gt_bboxes, target_gt_idx,
                                                     fg_mask, nc)
        align_metric = align_metric * mask_pos
        pos_align_max = align_metric.amax(dim=-1, keepdim=True)
        pos_overlap_max = (overlaps * mask_pos).amax(dim=-1, keepdim=True)
        norm_align = (align_metric * pos_overlap_max
                      / (pos_align_max + self.eps)).amax(dim=-2).unsqueeze(-1)
        return target_bboxes, target_scores * norm_align, fg_mask.bool()

    def _rescue_empty_gts(self, mask_in_gts, anc_points, gt_bboxes, mask_gt, n_finest):
        empty = (mask_in_gts.sum(dim=-1) == 0) & mask_gt.squeeze(-1).bool()
        if not bool(empty.any()):
            return mask_in_gts
        n_finest = n_finest or anc_points.shape[0]
        centers = (gt_bboxes[..., :2] + gt_bboxes[..., 2:]) / 2.0
        d = (anc_points[None, None, :n_finest, :] - centers[:, :, None, :]).pow(2).sum(-1)
        nearest = d.argmin(dim=-1, keepdim=True)
        fallback = torch.zeros_like(mask_in_gts)
        fallback.scatter_(-1, nearest, 1.0)
        return torch.where(empty.unsqueeze(-1), fallback, mask_in_gts)

    def _box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_valid):
        bs, n_anchors = pd_scores.shape[:2]
        n_max = gt_bboxes.shape[1]
        overlaps = torch.zeros(bs, n_max, n_anchors, dtype=pd_bboxes.dtype,
                               device=pd_bboxes.device)
        bbox_scores = torch.zeros_like(overlaps)
        batch_idx = torch.arange(bs, device=pd_scores.device).view(-1, 1).expand(-1, n_max)
        cls_idx = gt_labels.squeeze(-1).long()
        bbox_scores[mask_valid] = pd_scores[batch_idx, :, cls_idx][mask_valid]
        pd_exp = pd_bboxes.unsqueeze(1).expand(-1, n_max, -1, -1)[mask_valid]
        gt_exp = gt_bboxes.unsqueeze(2).expand(-1, -1, n_anchors, -1)[mask_valid]
        overlaps[mask_valid] = bbox_iou_batch(gt_exp, pd_exp).clamp_(min=0)
        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        return align_metric, overlaps

    def _select_topk(self, metrics, topk_mask):
        topk_metrics, topk_idxs = metrics.topk(self.topk, dim=-1, largest=True)
        topk_idxs = topk_idxs.masked_fill(~topk_mask, 0)
        count = torch.zeros(metrics.shape, dtype=torch.int8, device=metrics.device)
        ones = torch.ones_like(topk_idxs[:, :, :1], dtype=torch.int8)
        for k in range(self.topk):
            count.scatter_add_(-1, topk_idxs[:, :, k:k + 1], ones)
        count.masked_fill_(count > 1, 0)
        return count.to(metrics.dtype)

    def _targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask, nc):
        bs, n_max = gt_bboxes.shape[:2]
        offset = torch.arange(bs, device=gt_labels.device, dtype=torch.long).unsqueeze(-1)
        flat_idx = target_gt_idx + offset * n_max
        target_labels = gt_labels.long().flatten()[flat_idx].clamp_(min=0)
        target_bboxes = gt_bboxes.reshape(-1, 4)[flat_idx]
        target_scores = torch.zeros(target_labels.shape + (nc,), dtype=torch.float32,
                                    device=target_labels.device)
        target_scores.scatter_(2, target_labels.unsqueeze(-1), 1.0)
        return target_bboxes, target_scores * (fg_mask > 0).unsqueeze(-1)


class DetectionLoss(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, strides=STRIDES, topk=10,
                 alpha=0.5, beta=6.0, box_weight=7.5, cls_weight=1.0, cls_loss='vfl'):
        super().__init__()
        self.num_classes = num_classes
        self.strides = list(strides)
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.cls_loss = cls_loss
        self.assigner = TaskAlignedAssigner(topk=topk, num_classes=num_classes,
                                            alpha=alpha, beta=beta)

    @staticmethod
    def _pad_targets(targets, device):
        bs = len(targets)
        counts = [int(t['boxes'].shape[0]) for t in targets]
        n_max = max(counts) if counts else 0
        gt_bboxes = torch.zeros(bs, n_max, 4, dtype=torch.float32, device=device)
        gt_labels = torch.zeros(bs, n_max, 1, dtype=torch.long, device=device)
        mask_gt = torch.zeros(bs, n_max, 1, dtype=torch.float32, device=device)
        for b, t in enumerate(targets):
            n = counts[b]
            if n:
                gt_bboxes[b, :n] = t['boxes'].to(device=device, dtype=torch.float32)
                gt_labels[b, :n, 0] = t['labels'].to(device=device, dtype=torch.long)
                mask_gt[b, :n, 0] = 1.0
        return gt_labels, gt_bboxes, mask_gt

    def forward(self, predictions, targets):
        device = predictions[0].device
        bs = predictions[0].shape[0]
        nc = self.num_classes
        expected = 4 + nc
        if predictions[0].shape[-1] != expected:
            raise ValueError(
                "DetectionLoss expects a %d-channel head (4 box + %d cls); got %d. "
                "Train with use_obj=False." % (expected, nc, predictions[0].shape[-1]))
        anchor_points, stride_tensor = make_anchors(predictions, self.strides, device=device)
        n_finest = predictions[0].shape[1] * predictions[0].shape[2]
        flat = torch.cat([p.reshape(bs, -1, expected) for p in predictions], dim=1)
        pred_dist = flat[..., :4]
        pred_logits = flat[..., 4:]
        pred_bboxes = dist2bbox(pred_dist * stride_tensor, anchor_points)
        gt_labels, gt_bboxes, mask_gt = self._pad_targets(targets, device)
        target_bboxes, target_scores, fg_mask = self.assigner(
            pred_logits.detach().sigmoid(), pred_bboxes.detach(), anchor_points,
            gt_labels, gt_bboxes, mask_gt, n_finest=n_finest)
        target_scores_sum = target_scores.sum().clamp(min=1.0)
        if self.cls_loss == 'bce':
            loss_cls = soft_bce_loss(pred_logits, target_scores) / target_scores_sum
        else:
            loss_cls = varifocal_loss(pred_logits, target_scores) / target_scores_sum
        if bool(fg_mask.any()):
            weight = target_scores.sum(-1)[fg_mask]
            ciou = compute_ciou_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
            loss_box = (ciou * weight).sum() / target_scores_sum
        else:
            loss_box = pred_bboxes.sum() * 0.0
        total = self.cls_weight * loss_cls + self.box_weight * loss_box
        return total, {
            'loss_cls': float(loss_cls.detach()),
            'loss_box': float(loss_box.detach()),
            'loss_total': float(total.detach()),
            'num_pos': int(fg_mask.sum()),
        }
