"""Gán nhãn mục tiêu và hàm mất mát.

Bài toán trung tâm của file này: ảnh có 8400 ô lưới nhưng chỉ vài vật. Ô nào phải
chịu trách nhiệm cho vật nào? Trả lời sai câu đó thì mọi thứ khác vô nghĩa.

Cách làm cũ là gán theo IoU với hộp neo, tách rời khỏi việc phân lớp. Task-Aligned
Assigner gán theo một chỉ số ghép cả hai:

    metric = (điểm lớp) ^ alpha  x  (IoU) ^ beta        alpha = 0.5, beta = 6.0

Ô vừa nhận đúng lớp vừa định vị tốt mới được chọn. beta = 6.0 lớn hơn alpha rất
nhiều nên IoU chi phối, nhưng điểm lớp vẫn đủ sức phá thế hoà giữa các ô định vị
ngang nhau. Nhờ vậy hai nhánh phân lớp và hồi quy được kéo về cùng một hướng, thay
vì mô hình có ô định vị giỏi mà đoán sai lớp.

Thứ tự đọc gợi ý:
    select_candidates_in_gts -> TaskAlignedAssigner.forward -> select_highest_overlaps
    -> compute_ciou_loss -> varifocal_loss -> DetectionLoss
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.misc import NUM_CLASSES, STRIDES, make_anchors, dist2bbox, bbox_iou_batch


def compute_ciou_loss(pred_boxes, target_boxes, eps=1e-7):
    """Complete IoU loss: IoU + khoảng cách tâm + độ lệch tỉ lệ khung.

    Vì sao không dùng Smooth-L1: L1 tối ưu bốn toạ độ độc lập nhau, trong khi thứ
    được chấm là IoU. Hai hộp có cùng sai số L1 có thể cho IoU rất khác nhau.

    Vì sao không dùng IoU trần: khi hai hộp KHÔNG giao nhau thì IoU = 0 và đạo hàm
    cũng bằng 0 — mô hình không biết phải dịch hộp về hướng nào. CIoU thêm hai số
    hạng luôn có đạo hàm:
      - rho2/c2: bình phương khoảng cách hai tâm, chuẩn hoá theo đường chéo khung
        bao chung. Kéo hộp lại gần nhau ngay cả khi chưa giao.
      - alpha*v: phạt lệch tỉ lệ khung, để hộp không những đúng chỗ mà còn đúng dáng.

    Returns:
        Tensor cùng shape phần đầu của đầu vào; giá trị càng nhỏ càng khớp.
    """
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
    # cw, ch là cạnh của khung bao NHỎ NHẤT chứa cả hai hộp; c2 là bình phương đường
    # chéo của nó, dùng làm mẫu số chuẩn hoá để loss không phụ thuộc kích thước ảnh.
    cw = (torch.max(x2_p, x2_g) - torch.min(x1_p, x1_g)).clamp(min=0)
    ch = (torch.max(y2_p, y2_g) - torch.min(y1_p, y1_g)).clamp(min=0)
    c2 = cw ** 2 + ch ** 2 + eps
    # (x1+x2) là hai lần toạ độ tâm, nên hiệu bình phương chia 4 ra đúng bình phương
    # khoảng cách giữa hai tâm — tránh phải chia 2 hai lần.
    rho2 = (((x1_g + x2_g) - (x1_p + x2_p)) ** 2
            + ((y1_g + y2_g) - (y1_p + y2_p)) ** 2) / 4.0
    # v đo lệch tỉ lệ khung qua góc arctan(w/h); 4/pi^2 chuẩn hoá v về đoạn [0, 1].
    v = (4.0 / (math.pi ** 2)) * (torch.atan(w_g / h_g) - torch.atan(w_p / h_p)).pow(2)
    # alpha là trọng số đánh đổi, cố tình CẮT ĐẠO HÀM: nó chỉ nói "lúc này nên coi
    # trọng tỉ lệ khung đến đâu". Cho nó nhận gradient sẽ khiến mô hình tối ưu chính
    # trọng số thay vì tối ưu hộp. Khi IoU thấp, alpha nhỏ — lo chồng khít trước đã.
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    return 1.0 - (iou - rho2 / c2 - alpha * v)


def varifocal_loss(pred_logits, target_scores, alpha=0.75, gamma=2.0):
    """Varifocal loss — bất đối xứng giữa mẫu dương và mẫu âm.

    Khác Focal loss ở chỗ then chốt: Focal hạ trọng số cả mẫu dương lẫn mẫu âm dễ,
    còn Varifocal chỉ hạ trọng số mẫu ÂM. Mẫu dương giữ nguyên trọng số bằng chính
    `target_scores`, mà giá trị đó là IoU đã chuẩn hoá chứ không phải 1.

    Hệ quả: mô hình được dạy xuất ra điểm tin cậy TỈ LỆ VỚI chất lượng định vị. Ô
    định vị tốt học xuất 0.9, ô định vị tệ học xuất 0.3. Đúng thứ mAP cần, vì mAP xếp
    hạng hộp theo điểm — điểm cao mà hộp lệch sẽ kéo precision xuống ở đầu danh sách.

    Args:
        pred_logits: logit thô, chưa qua sigmoid.
        target_scores: [.., nc] điểm mục tiêu, 0 với ô âm.
        alpha: trọng số phần mẫu âm. gamma: số mũ hạ trọng số mẫu âm dễ.

    Returns:
        Tổng loss (chưa chia); phần chuẩn hoá do DetectionLoss lo.
    """
    # detach: trọng số chỉ dùng để cân nhắc, không được tạo đường gradient thứ hai.
    p = pred_logits.detach().sigmoid()
    pos = target_scores > 0
    # Ô dương: trọng số = điểm mục tiêu. Ô âm: alpha * p^gamma — ô nào mô hình đã tự
    # tin là "không có gì" (p nhỏ) thì gần như bị bỏ qua, dồn sức cho ô khó.
    weight = torch.where(pos, target_scores, alpha * p.pow(gamma))
    ce = F.binary_cross_entropy_with_logits(
        pred_logits.float(), target_scores.float(), reduction='none')
    return (ce * weight).sum()


def soft_bce_loss(pred_logits, target_scores):
    """BCE trần, không đánh trọng số — dùng làm đường so sánh cho Varifocal."""
    return F.binary_cross_entropy_with_logits(
        pred_logits.float(), target_scores.float(), reduction='none').sum()


def select_candidates_in_gts(xy_centers, gt_bboxes, eps=1e-9):
    """Lọc thô: ô nào có tâm nằm BÊN TRONG hộp thật.

    Bước sàng đầu tiên của assigner. Một ô mà tâm nằm ngoài vật thì gần như chắc chắn
    không nên chịu trách nhiệm cho vật đó, và loại nó ở đây giúp bước tính IoU sau
    rẻ đi rất nhiều.

    Args:
        xy_centers: [n_anchors, 2] tâm mọi ô.
        gt_bboxes: [bs, n_max, 4] hộp thật đã đệm về cùng số lượng.

    Returns:
        [bs, n_max, n_anchors] mặt nạ bool.
    """
    bs, n_max = gt_bboxes.shape[:2]
    lt, rb = gt_bboxes.reshape(-1, 1, 4).chunk(2, dim=2)
    # Bốn khoảng cách từ tâm ô ra bốn cạnh. Tâm nằm trong hộp khi và chỉ khi CẢ BỐN
    # đều dương — nên chỉ cần kiểm tra giá trị nhỏ nhất.
    deltas = torch.cat((xy_centers[None] - lt, rb - xy_centers[None]), dim=2)
    return deltas.amin(dim=2).gt_(eps).reshape(bs, n_max, -1)


def select_highest_overlaps(mask_pos, overlaps, n_max):
    """Giải quyết tranh chấp: một ô chỉ được phục vụ đúng một vật.

    Cái cốc đặt trên cái ghế thì nhiều ô nằm trong cả hai hộp. Nếu để một ô mang hai
    nhãn, hai mục tiêu mâu thuẫn sẽ triệt tiêu nhau và ô đó học ra thứ vô nghĩa. Ở
    đây ô tranh chấp được trao cho vật mà nó có IoU cao nhất.

    Args:
        mask_pos: [bs, n_max, n_anchors] ô nào đang được gán cho vật nào.
        overlaps: [bs, n_max, n_anchors] IoU tương ứng.

    Returns:
        (target_gt_idx, fg_mask, mask_pos) — chỉ số vật của từng ô, mặt nạ ô dương,
        và mặt nạ đã gỡ tranh chấp.
    """
    fg_mask = mask_pos.sum(dim=-2)
    if fg_mask.max() > 1:
        # Chỉ những ô bị nhiều vật cùng nhận mới phải xử lý.
        multi = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max, -1)
        best_idx = overlaps.argmax(dim=1)
        is_best = torch.zeros_like(mask_pos)
        is_best.scatter_(1, best_idx.unsqueeze(1), 1)
        mask_pos = torch.where(multi, is_best, mask_pos)
        fg_mask = mask_pos.sum(dim=-2)
    return mask_pos.argmax(dim=-2), fg_mask, mask_pos


class TaskAlignedAssigner(nn.Module):
    """Quyết định ô lưới nào là mẫu dương cho vật nào.

    Đây là phần khó nhất và cũng là phần dễ bị hỏi sâu nhất của toàn dự án.

    Args:
        topk: mỗi vật lấy nhiều nhất bấy nhiêu ô tốt nhất. 10 là thoả hiệp — quá ít
            thì tín hiệu học thưa, quá nhiều thì nhận cả ô kém vào làm mẫu dương.
        alpha: số mũ của điểm lớp trong chỉ số căn chỉnh.
        beta: số mũ của IoU. Lớn hơn alpha nhiều nên IoU giữ vai trò chính.
    """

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
        """Sinh mục tiêu huấn luyện cho mọi ô.

        Toàn bộ hàm chạy dưới no_grad: việc gán nhãn là một quyết định, không phải
        một phép tính cần đạo hàm. Cho gradient chảy qua đây sẽ khiến mô hình học
        cách gán nhãn dễ cho mình thay vì học nhìn ảnh.

        Returns:
            (target_bboxes, target_scores, fg_mask) — hộp mục tiêu của từng ô, điểm
            mục tiêu từng lớp, và mặt nạ ô dương.
        """
        bs, n_anchors, nc = pd_scores.shape
        n_max = gt_bboxes.shape[1]
        if n_max == 0:
            # Cả batch không có vật nào: mọi ô là âm. Vẫn phải trả đúng shape.
            return (torch.zeros_like(pd_bboxes),
                    torch.zeros_like(pd_scores),
                    torch.zeros(bs, n_anchors, dtype=torch.bool, device=pd_scores.device))
        pd_scores = pd_scores.float()
        pd_bboxes = pd_bboxes.float()
        # Bước 1 - sàng thô theo vị trí.
        mask_in_gts = select_candidates_in_gts(anc_points, gt_bboxes).float()
        mask_in_gts = self._rescue_empty_gts(mask_in_gts, anc_points, gt_bboxes,
                                             mask_gt, n_finest)
        # mask_gt loại các khe đệm do _pad_targets tạo ra.
        mask_valid = mask_in_gts * mask_gt
        # Bước 2 - chấm điểm căn chỉnh cho từng cặp (vật, ô).
        align_metric, overlaps = self._box_metrics(pd_scores, pd_bboxes, gt_labels,
                                                   gt_bboxes, mask_valid.bool())
        # Bước 3 - mỗi vật giữ topk ô điểm cao nhất.
        topk_mask = mask_gt.expand(-1, -1, self.topk).bool()
        mask_pos = self._select_topk(align_metric, topk_mask) * mask_valid
        # Bước 4 - gỡ tranh chấp giữa các vật.
        target_gt_idx, fg_mask, mask_pos = select_highest_overlaps(mask_pos, overlaps, n_max)
        target_bboxes, target_scores = self._targets(gt_labels, gt_bboxes, target_gt_idx,
                                                     fg_mask, nc)
        # Bước 5 - chuẩn hoá điểm mục tiêu. Đây là mấu chốt của "task-aligned": thay
        # vì dạy mọi ô dương xuất ra 1.0, ta co điểm mục tiêu theo mức căn chỉnh của
        # chính ô đó, lấy IoU tốt nhất của vật làm trần. Ô tốt nhất của một vật học
        # xuất ra đúng IoU của nó; ô kém hơn học xuất ra ít hơn theo tỉ lệ.
        align_metric = align_metric * mask_pos
        pos_align_max = align_metric.amax(dim=-1, keepdim=True)
        pos_overlap_max = (overlaps * mask_pos).amax(dim=-1, keepdim=True)
        norm_align = (align_metric * pos_overlap_max
                      / (pos_align_max + self.eps)).amax(dim=-2).unsqueeze(-1)
        return target_bboxes, target_scores * norm_align, fg_mask.bool()

    def _rescue_empty_gts(self, mask_in_gts, anc_points, gt_bboxes, mask_gt, n_finest):
        """Cứu những vật nhỏ hơn một ô lưới, vốn không có ô nào có tâm nằm trong.

        Ở tầng stride 8, một vật nhỏ hơn 8x8 pixel có thể lọt hoàn toàn vào giữa bốn
        tâm ô mà không chứa tâm nào. Không cứu thì vật đó không bao giờ có mẫu dương,
        và mô hình vĩnh viễn không học được lớp vật nhỏ.

        Cách cứu: gán ô có tâm GẦN tâm vật nhất, và chỉ xét trong `n_finest` ô đầu —
        tức tầng đặc trưng mịn nhất, đúng tầng dành cho vật nhỏ.
        """
        empty = (mask_in_gts.sum(dim=-1) == 0) & mask_gt.squeeze(-1).bool()
        if not bool(empty.any()):
            return mask_in_gts
        n_finest = n_finest or anc_points.shape[0]
        centers = (gt_bboxes[..., :2] + gt_bboxes[..., 2:]) / 2.0
        # Bình phương khoảng cách là đủ để so sánh, khỏi tốn phép căn.
        d = (anc_points[None, None, :n_finest, :] - centers[:, :, None, :]).pow(2).sum(-1)
        nearest = d.argmin(dim=-1, keepdim=True)
        fallback = torch.zeros_like(mask_in_gts)
        fallback.scatter_(-1, nearest, 1.0)
        return torch.where(empty.unsqueeze(-1), fallback, mask_in_gts)

    def _box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_valid):
        """Tính chỉ số căn chỉnh `cls^alpha * IoU^beta` cho mọi cặp (vật, ô).

        Returns:
            (align_metric, overlaps), cả hai shape [bs, n_max, n_anchors].
        """
        bs, n_anchors = pd_scores.shape[:2]
        n_max = gt_bboxes.shape[1]
        overlaps = torch.zeros(bs, n_max, n_anchors, dtype=pd_bboxes.dtype,
                               device=pd_bboxes.device)
        bbox_scores = torch.zeros_like(overlaps)
        # Chỉ lấy điểm của ĐÚNG lớp mà vật đó thuộc về, không phải điểm lớp cao nhất.
        batch_idx = torch.arange(bs, device=pd_scores.device).view(-1, 1).expand(-1, n_max)
        cls_idx = gt_labels.squeeze(-1).long()
        # Chỉ tính trên các ô hợp lệ: ma trận đầy đủ [bs, n_max, n_anchors, 4] sẽ rất
        # tốn bộ nhớ, còn ở đây chỉ tính trên phần được mặt nạ chọn.
        bbox_scores[mask_valid] = pd_scores[batch_idx, :, cls_idx][mask_valid]
        pd_exp = pd_bboxes.unsqueeze(1).expand(-1, n_max, -1, -1)[mask_valid]
        gt_exp = gt_bboxes.unsqueeze(2).expand(-1, -1, n_anchors, -1)[mask_valid]
        overlaps[mask_valid] = bbox_iou_batch(gt_exp, pd_exp).clamp_(min=0)
        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        return align_metric, overlaps

    def _select_topk(self, metrics, topk_mask):
        """Mỗi vật giữ lại `topk` ô có chỉ số căn chỉnh cao nhất."""
        topk_metrics, topk_idxs = metrics.topk(self.topk, dim=-1, largest=True)
        # Khe đệm (vật không có thật) bị ép về chỉ số 0; bước masked_fill dưới sẽ dọn.
        topk_idxs = topk_idxs.masked_fill(~topk_mask, 0)
        count = torch.zeros(metrics.shape, dtype=torch.int8, device=metrics.device)
        ones = torch.ones_like(topk_idxs[:, :, :1], dtype=torch.int8)
        # Đếm bằng scatter_add thay vì scatter_ để phát hiện chỉ số lặp.
        for k in range(self.topk):
            count.scatter_add_(-1, topk_idxs[:, :, k:k + 1], ones)
        # count > 1 nghĩa là một ô bị chọn nhiều lần — dấu hiệu của khe đệm bị dồn về
        # chỉ số 0. Xoá hẳn thay vì giữ, vì đó không phải lựa chọn thật.
        count.masked_fill_(count > 1, 0)
        return count.to(metrics.dtype)

    def _targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask, nc):
        """Trải chỉ số vật thành hộp mục tiêu và điểm mục tiêu one-hot cho từng ô."""
        bs, n_max = gt_bboxes.shape[:2]
        # Trải phẳng chiều batch: cộng offset b * n_max để chỉ số trong từng ảnh trở
        # thành chỉ số toàn cục, rồi lập chỉ mục một lần trên tensor đã reshape.
        offset = torch.arange(bs, device=gt_labels.device, dtype=torch.long).unsqueeze(-1)
        flat_idx = target_gt_idx + offset * n_max
        target_labels = gt_labels.long().flatten()[flat_idx].clamp_(min=0)
        target_bboxes = gt_bboxes.reshape(-1, 4)[flat_idx]
        target_scores = torch.zeros(target_labels.shape + (nc,), dtype=torch.float32,
                                    device=target_labels.device)
        target_scores.scatter_(2, target_labels.unsqueeze(-1), 1.0)
        # Nhân fg_mask để mọi ô âm về 0 — ô âm không có lớp nào cả.
        return target_bboxes, target_scores * (fg_mask > 0).unsqueeze(-1)


class DetectionLoss(nn.Module):
    """Ghép ba mảnh: gán nhãn, loss phân lớp, loss hồi quy hộp.

    Không có thành phần objectness: điểm lớp đã kiêm luôn vai trò đó nhờ Varifocal
    dạy điểm tỉ lệ với IoU. Thêm một nhánh objectness nữa sẽ chia đôi tín hiệu mà
    không thêm thông tin.

    Args:
        box_weight: 7.5 so với cls_weight 1.0. Chênh lệch lớn vì CIoU nằm trong đoạn
            [0, 2] còn loss phân lớp đã chia cho tổng điểm nên nhỏ hơn nhiều; không
            cân lại thì nhánh hộp gần như không được học.
        cls_loss: 'vfl' (Varifocal) hoặc 'bce' để so sánh.
    """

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
        """Đệm nhãn về cùng số lượng để xếp thành tensor.

        Mỗi ảnh có số vật khác nhau nên không xếp chồng trực tiếp được. Đệm về n_max
        rồi kèm `mask_gt` đánh dấu khe nào là thật — assigner dùng mặt nạ đó để bỏ
        qua phần đệm.

        Returns:
            (gt_labels [bs, n_max, 1], gt_bboxes [bs, n_max, 4], mask_gt [bs, n_max, 1])
        """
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
        """Tính loss cho một batch.

        Returns:
            (total, dict thống kê) — dict để ghi log, đã tách khỏi đồ thị tính toán.
        """
        device = predictions[0].device
        bs = predictions[0].shape[0]
        nc = self.num_classes
        expected = 4 + nc
        if predictions[0].shape[-1] != expected:
            raise ValueError(
                "DetectionLoss expects a %d-channel head (4 box + %d cls); got %d. "
                "Train with use_obj=False." % (expected, nc, predictions[0].shape[-1]))
        anchor_points, stride_tensor = make_anchors(predictions, self.strides, device=device)
        # Số ô của tầng mịn nhất, truyền xuống để _rescue_empty_gts chỉ tìm ô cứu trợ
        # trong tầng đó.
        n_finest = predictions[0].shape[1] * predictions[0].shape[2]
        # Nối mọi tầng thành một dãy ô duy nhất, đúng thứ tự mà make_anchors đã dùng.
        flat = torch.cat([p.reshape(bs, -1, expected) for p in predictions], dim=1)
        pred_dist = flat[..., :4]
        pred_logits = flat[..., 4:]
        # Nhân stride_tensor để đổi khoảng cách từ đơn vị-stride sang pixel, rồi mới
        # giải mã thành hộp.
        pred_bboxes = dist2bbox(pred_dist * stride_tensor, anchor_points)
        gt_labels, gt_bboxes, mask_gt = self._pad_targets(targets, device)
        # detach cả hai đầu vào của assigner: quyết định gán nhãn không được kéo
        # gradient, nếu không mô hình sẽ tự chọn nhãn dễ cho mình.
        target_bboxes, target_scores, fg_mask = self.assigner(
            pred_logits.detach().sigmoid(), pred_bboxes.detach(), anchor_points,
            gt_labels, gt_bboxes, mask_gt, n_finest=n_finest)
        # Chuẩn hoá theo TỔNG ĐIỂM mục tiêu chứ không theo số ô dương: ô căn chỉnh
        # kém đóng góp ít vào mẫu số, nên loss không bị loãng bởi mẫu dương chất
        # lượng thấp. clamp(min=1.0) chặn chia cho 0 khi batch không có vật nào.
        target_scores_sum = target_scores.sum().clamp(min=1.0)
        if self.cls_loss == 'bce':
            loss_cls = soft_bce_loss(pred_logits, target_scores) / target_scores_sum
        else:
            loss_cls = varifocal_loss(pred_logits, target_scores) / target_scores_sum
        if bool(fg_mask.any()):
            # Loss hộp chỉ tính trên ô dương, và còn được đánh trọng số theo điểm mục
            # tiêu: ô căn chỉnh tốt có tiếng nói lớn hơn khi chỉnh vị trí hộp.
            weight = target_scores.sum(-1)[fg_mask]
            ciou = compute_ciou_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
            loss_box = (ciou * weight).sum() / target_scores_sum
        else:
            # Batch không có ô dương nào: trả 0 nhưng vẫn PHẢI nối vào đồ thị tính
            # toán, nếu không optimizer sẽ báo tham số không nhận gradient.
            loss_box = pred_bboxes.sum() * 0.0
        total = self.cls_weight * loss_cls + self.box_weight * loss_box
        return total, {
            'loss_cls': float(loss_cls.detach()),
            'loss_box': float(loss_box.detach()),
            'loss_total': float(total.detach()),
            'num_pos': int(fg_mask.sum()),
        }
