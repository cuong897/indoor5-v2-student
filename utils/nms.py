"""Giải mã dự đoán, khử trùng hộp, và hợp nhất kết quả nhiều lượt.

Đường đi của một ảnh qua file này:

    đầu ra thô của mạng
      -> decode_all_predictions   (l,t,r,b) -> xyxy trong hệ ảnh 640
      -> per_class_nms            bỏ hộp trùng, TỪNG LỚP RIÊNG
      -> post_process             đưa về toạ độ ảnh gốc
      -> weighted_box_fusion      gộp nhiều lượt TTA (tuỳ chọn)

`per_class_nms` là phần đề yêu cầu tự triển khai. `nms_greedy` bên dưới nó là bản
NMS viết tay; nhánh 'torchvision' chỉ để đối chiếu kết quả, không dùng khi nộp.
"""
import torch

from utils.misc import NUM_CLASSES, clip_boxes


def decode_all_predictions(predictions, strides, img_size, num_classes=NUM_CLASSES):
    """Đổi đầu ra thô của mạng thành hộp xyxy và điểm tin cậy.

    Phải khớp từng dấu với utils.misc.dist2bbox — hàm kia dùng lúc tính loss, hàm
    này dùng lúc suy luận. Lệch nhau là mô hình học một đằng, dự đoán một nẻo.

    Args:
        predictions: danh sách tensor [B, H, W, C] theo từng tầng.
        strides: stride tương ứng từng tầng.
        img_size: cạnh ảnh vuông đã letterbox, dùng để kẹp hộp trong khung.

    Returns:
        Danh sách dict theo từng ảnh trong batch, mỗi dict có 'boxes' [N, 4] và
        'scores' [N, num_classes], với N là tổng số ô của mọi tầng.
    """
    all_boxes, all_scores = [], []
    for pred, stride in zip(predictions, strides):
        B, H, W, C = pred.shape
        # Suy ra có nhánh objectness hay không từ chính số kênh, thay vì bắt người
        # gọi truyền cờ — tránh nguy cơ cờ và trọng số nói khác nhau.
        has_obj = (C == 5 + num_classes)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=pred.device, dtype=pred.dtype),
            torch.arange(W, device=pred.device, dtype=pred.dtype),
            indexing='ij')
        # +0.5 lấy tâm ô, giống hệt make_anchors bên phía huấn luyện.
        cell_cx = (grid_x.unsqueeze(0) + 0.5) * stride
        cell_cy = (grid_y.unsqueeze(0) + 0.5) * stride
        # Mạng dự đoán khoảng cách theo đơn vị stride nên phải nhân lại. Dấu trừ cho
        # trái/trên và dấu cộng cho phải/dưới là hệ quả của trục y hướng xuống.
        x1 = cell_cx - pred[..., 0] * stride
        y1 = cell_cy - pred[..., 1] * stride
        x2 = cell_cx + pred[..., 2] * stride
        y2 = cell_cy + pred[..., 3] * stride
        # reshape(B, -1, 4) trải phẳng lưới row-major: ô (r, c) nằm ở chỉ số r*W + c.
        boxes = torch.stack([x1, y1, x2, y2], dim=-1).reshape(B, -1, 4)
        # Lấy num_classes kênh CUỐI, đếm ngược, nên đúng dù có hay không có obj.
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
    """Non-Maximum Suppression tham lam, tự cài đặt.

    Thuật toán: xếp hộp theo điểm giảm dần; lấy hộp cao điểm nhất, loại mọi hộp còn
    lại có IoU với nó vượt ngưỡng; lặp lại với hộp cao điểm nhất còn sống.

    Args:
        boxes: [N, 4] xyxy. scores: [N] điểm tin cậy.
        iou_thresh: IoU vượt ngưỡng này thì bị coi là trùng và bị loại.
        max_keep: dừng sớm khi đã giữ đủ.

    Returns:
        Tensor chỉ số các hộp được giữ, theo thứ tự điểm giảm dần.
    """
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    device = boxes.device
    order = scores.argsort(descending=True)
    # Chuyển sang CPU: vòng lặp Python với vài trăm bước mà mỗi bước phóng một kernel
    # GPU thì chi phí đồng bộ lớn hơn hẳn phần tính toán.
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
        # Tính IoU của hộp i với TẤT CẢ hộp cùng lúc rồi cập nhật mặt nạ một lần,
        # thay vì lặp lồng nhau. Hộp đã chết vẫn được tính nhưng phép AND giữ nguyên
        # trạng thái của chúng.
        lt = torch.max(b[i, :2], b[:, :2])
        rb = torch.min(b[i, 2:], b[:, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        alive &= (inter / (areas[i] + areas - inter + 1e-7)) <= iou_thresh
    if not keep:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.stack(keep).to(device)


def _nms(boxes, scores, iou_thresh, max_keep, impl):
    """Chọn bản cài NMS. 'greedy' là bản tự viết và là mặc định khi nộp bài."""
    if impl == 'torchvision':
        import torchvision.ops as ops
        return ops.nms(boxes, scores, iou_thresh)[:max_keep]
    return nms_greedy(boxes, scores, iou_thresh, max_keep=max_keep)


def per_class_nms(boxes, scores, num_classes=NUM_CLASSES, conf_thresh=0.01,
                  iou_thresh=0.6, max_pre_nms=1000, max_detections=100,
                  min_size=2.0, max_aspect=25.0, impl='greedy'):
    """NMS chạy độc lập cho từng lớp — phần đề bắt buộc tự triển khai.

    Vì sao phải tách theo lớp: cái cốc đặt trên cái ghế cho hai hộp chồng nhau rất
    nhiều, nhưng đó là hai vật THẬT. NMS không phân biệt lớp sẽ xoá mất một trong
    hai. Tách theo lớp thì hai hộp đó không bao giờ cạnh tranh nhau.

    Args:
        boxes: [N, 4] hộp đã giải mã. scores: [N, num_classes].
        conf_thresh: ngưỡng điểm tối thiểu. Để rất thấp (0.01) vì mAP là chỉ số xếp
            hạng — hộp điểm thấp nằm cuối danh sách thì vô hại, còn bỏ sót nó thì
            mất recall vĩnh viễn.
        iou_thresh: ngưỡng trùng lặp trong một lượt.
        max_pre_nms: cắt bớt trước khi chạy NMS cho đỡ tốn.
        min_size, max_aspect: loại hộp suy biến — quá nhỏ hoặc quá dài ngoẵng.

    Returns:
        (boxes [M, 4], scores [M], labels [M]) với M <= max_detections.
    """
    device = boxes.device
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    ratio = torch.maximum(w / h.clamp(min=1e-6), h / w.clamp(min=1e-6))
    # Lọc hình dạng làm một lần cho mọi lớp, vì nó không phụ thuộc lớp.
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
        # Ảnh không có phát hiện nào vẫn phải trả tensor rỗng đúng shape, vì đề đòi
        # xuất "boxes": [] chứ không được bỏ trống ảnh.
        return (torch.zeros(0, 4, device=device),
                torch.zeros(0, device=device),
                torch.zeros(0, dtype=torch.long, device=device))
    out_boxes = torch.cat(keep_boxes, 0)
    out_scores = torch.cat(keep_scores, 0)
    out_labels = torch.cat(keep_labels, 0)
    # Cắt lần cuối trên toàn bộ các lớp: giới hạn max_detections là của cả ảnh, chứ
    # không phải của mỗi lớp.
    if out_scores.numel() > max_detections:
        top = out_scores.topk(max_detections)[1]
        out_boxes, out_scores, out_labels = out_boxes[top], out_scores[top], out_labels[top]
    return out_boxes, out_scores, out_labels


def post_process(predictions, strides, img_size, orig_sizes, metas=None, conf_thresh=0.01,
                 nms_thresh=0.6, num_classes=NUM_CLASSES, max_detections=100,
                 impl='greedy'):
    """Ghép cả ba bước: giải mã, NMS theo lớp, rồi đưa về toạ độ ảnh gốc.

    Args:
        orig_sizes: danh sách (cao, rộng) của từng ảnh gốc trong batch.
        metas: biên lai letterbox từng ảnh. Bỏ trống thì coi như ảnh bị kéo méo cho
            vuông và quy đổi bằng tỉ lệ đơn giản.

    Returns:
        Danh sách dict {'boxes', 'scores', 'labels'} theo từng ảnh, toạ độ đã ở hệ
        ảnh gốc và đã được kẹp trong khung.
    """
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
                # Trừ đệm TRƯỚC rồi mới chia hệ số — thứ tự không đảo được, xem
                # utils.preprocess.invert_boxes.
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
    """Hợp nhất kết quả của nhiều lượt TTA thành một tập hộp duy nhất.

    Khác NMS ở chỗ quan trọng: NMS *chọn* một hộp và vứt phần còn lại; WBF *trung
    bình có trọng số* cả cụm, nên vị trí cuối cùng chính xác hơn từng hộp riêng lẻ.
    Đây là nguồn gốc phần lớn chênh lệch 0.5074 -> 0.5763 khi bật TTA.

    Args:
        boxes_list, scores_list, labels_list: kết quả của từng lượt TTA.
        iou_thresh: ngưỡng để gom hai hộp vào cùng một cụm.
        n_models: số lượt đã chạy, dùng để tính mức đồng thuận.
        agree_power: số mũ áp lên mức đồng thuận. Hộp mà chỉ 1/5 lượt nhìn thấy bị
            hạ điểm mạnh; hộp cả 5 lượt đều thấy giữ nguyên điểm.

    Returns:
        (boxes, scores, labels) đã hợp nhất.
    """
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
    # Gom cụm trong từng lớp riêng, cùng lý do với per_class_nms.
    for c in labels.unique():
        m = labels == c
        cb, cs = boxes[m], scores[m]
        order = cs.argsort(descending=True)
        cb, cs = cb[order], cs[order]
        areas = (cb[:, 2] - cb[:, 0]).clamp(min=0) * (cb[:, 3] - cb[:, 1]).clamp(min=0)
        # Ma trận IoU đầy đủ, tính một lần: rẻ hơn tính lại trong vòng lặp.
        lt = torch.max(cb[:, None, :2], cb[None, :, :2])
        rb = torch.min(cb[:, None, 2:], cb[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        ious = inter / (areas[:, None] + areas[None, :] - inter + 1e-7)
        used = torch.zeros(cb.shape[0], dtype=torch.bool)
        for i in range(cb.shape[0]):
            if used[i]:
                continue
            # Cụm = mọi hộp đủ trùng với hộp i và chưa thuộc cụm nào. Vì đã xếp theo
            # điểm giảm dần, hộp i luôn là hộp mạnh nhất của cụm mình.
            cluster = (ious[i] >= iou_thresh) & (~used)
            used |= cluster
            # Trung bình toạ độ với trọng số là điểm: hộp tự tin hơn kéo kết quả về
            # phía nó mạnh hơn.
            w = cs[cluster].unsqueeze(-1)
            out_b.append((cb[cluster] * w).sum(0) / w.sum().clamp(min=1e-7))
            # min(1.0, ...) vì một lượt có thể sinh nhiều hộp cùng rơi vào một cụm.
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
