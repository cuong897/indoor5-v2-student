"""Từ vựng hình học dùng chung cho cả huấn luyện và suy luận.

Mọi hộp bao trong dự án đều ở định dạng xyxy = [x1, y1, x2, y2], toạ độ tính theo
điểm ảnh với gốc ở góc trên-trái và **trục y hướng xuống**. Do đó y1 là cạnh trên,
y2 là cạnh dưới, và luôn có x1 < x2, y1 < y2.

x2/y2 theo quy ước nửa mở (loại trừ), nên w = x2 - x1 mà không cần +1.
"""
import torch

CLASSES = ["bottle", "cup", "chair", "laptop", "backpack"]
NUM_CLASSES = 5
IMG_SIZE = 640
# Trung bình/độ lệch chuẩn của ImageNet: backbone là ResNet pretrained nên ảnh vào
# phải được chuẩn hoá đúng phân phối mà nó đã quen.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Bốn tầng đặc trưng P2-P5. Mô hình dùng tầng nào là do tham số `levels` của
# SimpleDetector quyết định; mặc định khi huấn luyện là P3-P5, tức bỏ stride 4.
ALL_STRIDES = [4, 8, 16, 32]
STRIDES = ALL_STRIDES  # chỉ là mặc định của DetectionLoss; train.py luôn truyền model.strides


def make_anchors(predictions, strides, device=None, dtype=torch.float32):
    """Sinh toạ độ tâm của mọi ô lưới trên tất cả các tầng đặc trưng.

    Mô hình anchor-free không có hộp neo dựng sẵn; mỗi ô lưới tự dự đoán khoảng
    cách từ tâm nó ra bốn cạnh của hộp. Hàm này cung cấp cái "tâm" đó.

    Args:
        predictions: danh sách tensor [B, H, W, C], mỗi phần tử là một tầng.
        strides: bước nhảy tương ứng của từng tầng, ví dụ [8, 16, 32].

    Returns:
        (points, stride_tensor):
        - points [N, 2] — toạ độ (x, y) tâm ô, tính theo pixel trên ảnh vào.
        - stride_tensor [N, 1] — stride của tầng chứa ô đó, dùng để đổi khoảng
          cách từ đơn vị-stride sang pixel.
        N là tổng số ô của mọi tầng, nối liên tiếp theo thứ tự của `strides`.
    """
    pts, strd = [], []
    device = device or predictions[0].device
    for pred, stride in zip(predictions, strides):
        h, w = pred.shape[1], pred.shape[2]
        # +0.5 để lấy TÂM ô chứ không phải mép trên-trái. Bỏ nó đi thì mọi hộp lệch
        # nửa stride: 4 px ở tầng stride 8, 16 px ở tầng stride 32.
        sy = (torch.arange(h, device=device, dtype=dtype) + 0.5) * stride
        sx = (torch.arange(w, device=device, dtype=dtype) + 0.5) * stride
        gy, gx = torch.meshgrid(sy, sx, indexing='ij')
        # stack theo thứ tự (gx, gy) để khớp quy ước hộp — x trước, y sau — ngược
        # với thứ tự [hàng, cột] của meshgrid. reshape trải phẳng row-major, nên ô
        # ở (hàng r, cột c) nằm tại chỉ số r * w + c.
        pts.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
        strd.append(torch.full((h * w, 1), float(stride), device=device, dtype=dtype))
    return torch.cat(pts, 0), torch.cat(strd, 0)


def dist2bbox(distance, anchor_points):
    """Đổi bốn khoảng cách (l, t, r, b) thành hộp xyxy.

    Đây là phép giải mã dùng lúc tính loss. Bản dùng lúc suy luận nằm ở
    utils.nms.decode_all_predictions và phải khớp công thức với hàm này, nếu không
    mô hình sẽ học một hệ toạ độ và dự đoán ra một hệ khác.

    Args:
        distance: [..., 4] khoảng cách từ tâm ô ra trái/trên/phải/dưới, luôn không
            âm, tính theo đơn vị stride.
        anchor_points: [..., 2] toạ độ (x, y) tâm ô.
    """
    lt, rb = distance.chunk(2, dim=-1)
    # Trừ cho lt, cộng cho rb: đi sang trái hoặc lên trên làm toạ độ NHỎ đi, sang
    # phải hoặc xuống dưới làm toạ độ LỚN lên — hệ quả của trục y hướng xuống.
    return torch.cat((anchor_points - lt, anchor_points + rb), dim=-1)


def bbox2dist(bboxes, anchor_points):
    """Phép nghịch của dist2bbox — từ hộp xyxy về (l, t, r, b).

    Dùng để tạo nhãn hồi quy cho những ô được assigner gán là positive.
    """
    x1y1, x2y2 = bboxes.chunk(2, dim=-1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), dim=-1)


def compute_iou(boxes1, boxes2, eps=1e-7):
    """IoU theo từng cặp: boxes1[i] với boxes2[i].

    Args:
        boxes1, boxes2: [N, 4], cùng số hàng.

    Returns:
        [N] giá trị trong đoạn [0, 1].
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    # Vùng giao bắt đầu ở chỗ MUỘN hơn trong cả hai hộp (nên max) và kết thúc ở chỗ
    # SỚM hơn (nên min). Hai hộp rời nhau thì rb - lt âm và clamp(min=0) đưa diện
    # tích giao về 0.
    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    return (inter / (area1 + area2 - inter + eps)).clamp(min=0.0, max=1.0)


def bbox_iou_batch(boxes1, boxes2, eps=1e-7):
    """IoU theo từng cặp nhưng giữ nguyên mọi chiều batch phía trước.

    Khác compute_iou ở chỗ nhận shape tuỳ ý [..., 4] thay vì bắt buộc [N, 4], nên
    dùng thẳng được trong assigner nơi tensor có dạng [batch, số_vật, số_ô, 4].
    """
    a1, a2 = boxes1.chunk(2, -1)
    b1, b2 = boxes2.chunk(2, -1)
    inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp(min=0).prod(-1)
    area_a = (a2 - a1).clamp(min=0).prod(-1)
    area_b = (b2 - b1).clamp(min=0).prod(-1)
    return inter / (area_a + area_b - inter + eps)


def compute_iou_matrix(boxes1, boxes2, eps=1e-7):
    """Ma trận IoU giữa MỌI cặp: phần tử [i, j] là IoU của boxes1[i] với boxes2[j].

    Args:
        boxes1: [N, 4]. boxes2: [M, 4].

    Returns:
        [N, M]. Dùng cho NMS và cho việc ghép dự đoán với nhãn khi đánh giá.
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    # [:, None, ...] chèn thêm một chiều để broadcasting sinh đủ N x M cặp.
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    return (inter / (area1[:, None] + area2 - inter + eps)).clamp(min=0.0, max=1.0)


def xyxy_to_cxcywh(boxes):
    """Đổi [x1, y1, x2, y2] sang [cx, cy, w, h] — tâm và kích thước."""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return torch.stack([cx, cy, boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], dim=1)


def cxcywh_to_xyxy(boxes):
    """Phép nghịch của xyxy_to_cxcywh."""
    return torch.stack([
        boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
        boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2,
    ], dim=1)


def clip_boxes(boxes, max_w, max_h=None):
    """Ép hộp nằm trong khung ảnh, không rỗng và không lộn ngược.

    Bộ chấm từ chối hộp nằm ngoài ảnh, nên hàm này giữ bất biến
    0 <= x1 < x2 <= W và 0 <= y1 < y2 <= H.

    Sửa `boxes` tại chỗ rồi trả về chính nó.

    Args:
        max_w: chiều rộng ảnh.
        max_h: chiều cao ảnh; bỏ trống thì lấy bằng max_w (ảnh vuông).
    """
    if max_h is None:
        max_h = max_w
    if len(boxes) == 0:
        return boxes
    # Hai đầu kẹp KHÔNG đối xứng: x1 chỉ tới W-1 để còn chỗ cho ít nhất một pixel,
    # còn x2 được tới W vì nó là biên loại trừ.
    boxes[:, 0] = boxes[:, 0].clamp(min=0.0, max=float(max_w) - 1.0)
    boxes[:, 1] = boxes[:, 1].clamp(min=0.0, max=float(max_h) - 1.0)
    # torch.max(x1 + 1, ...) cứu trường hợp hộp lộn ngược: một hộp dự đoán nằm hẳn
    # ngoài mép trái hoặc mép trên, sau khi kẹp sẽ có x2 <= x1, cho bề rộng âm.
    boxes[:, 2] = torch.max(boxes[:, 0] + 1.0, boxes[:, 2].clamp(max=float(max_w)))
    boxes[:, 3] = torch.max(boxes[:, 1] + 1.0, boxes[:, 3].clamp(max=float(max_h)))
    return boxes
