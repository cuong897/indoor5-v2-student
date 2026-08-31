"""Hợp đồng hình học giữa ảnh gốc và ảnh vào mạng.

Mạng đòi mọi ảnh trong một batch cùng kích thước và chia hết cho 32, trong khi dữ
liệu có đủ tỉ lệ khung. Letterbox giải quyết bằng cách co giữ nguyên tỉ lệ rồi đệm
cho vuông.

Phép biến đổi đó phá huỷ thông tin, nên mỗi lần gọi trả kèm `meta` = (rx, ry, px, py)
— tờ biên lai ghi lại đã co bao nhiêu và đẩy đi đâu. Không có nó thì không thể đưa
hộp dự đoán về toạ độ ảnh gốc như bộ chấm yêu cầu.

Ba hàm phải luôn khớp nhau:
    resize_and_pad     -> sinh meta
    apply_meta_to_boxes -> kéo NHÃN theo ảnh   (lúc huấn luyện)
    invert_boxes        -> trả DỰ ĐOÁN về gốc  (lúc suy luận)
"""
import cv2
import numpy as np
import torch

from utils.misc import IMAGENET_MEAN, IMAGENET_STD

# 114 xấp xỉ trung bình ảnh tự nhiên (mean ImageNet x 255). Sau khi chuẩn hoá trừ
# mean, vùng đệm ra gần 0 — tức "không có tín hiệu". Đệm bằng 0 (đen tuyền) sẽ
# thành một vùng rất âm mà mô hình phải tốn sức học cách bỏ qua.
PAD_VALUE = 114


def resize_and_pad(image, size, mode='letterbox', pad_value=PAD_VALUE):
    """Đưa ảnh về khung vuông `size` x `size`.

    Args:
        image: mảng HWC (thứ tự numpy: cao trước, rộng sau).
        size: cạnh khung đích, ví dụ 640.
        mode: 'letterbox' giữ nguyên tỉ lệ khung rồi đệm; 'square' kéo méo cho khít.

    Returns:
        (canvas, meta) với meta = (rx, ry, px, py): hệ số co theo x và y, rồi số
        pixel đã đệm bên trái và bên trên.
    """
    h, w = image.shape[:2]
    if mode == 'square':
        # Kéo méo: mỗi trục một hệ số riêng, không đệm. Giữ lại để so sánh; nhánh
        # này làm biến dạng vật nên không dùng khi huấn luyện chính thức.
        out = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        return out, (size / w, size / h, 0.0, 0.0)
    # min chứ không phải hai hệ số riêng: một tỉ lệ duy nhất cho cả hai trục thì
    # vật không biến dạng. Lấy min đảm bảo cả hai chiều lọt trong khung; lấy max sẽ
    # làm chiều còn lại tràn ra ngoài và mất vật ở rìa.
    r = min(size / w, size / h)
    # max(1, ...) chặn ảnh cực dẹt cho ra 0 pixel — cv2.resize về 0 sẽ ném lỗi.
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    # cv2.resize nhận (rộng, cao) — NGƯỢC với thứ tự của shape.
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    canvas = np.full((size, size, 3), pad_value, dtype=image.dtype)
    top, left = int(round(py)), int(round(px))
    # Cắt lát theo [y, x] — quy ước mảng, ngược với quy ước hộp (x, y).
    canvas[top:top + nh, left:left + nw] = resized
    # Trả về `left`/`top` (số nguyên ĐÃ DÙNG THẬT) chứ không phải px/py (số thực).
    # Lệch nửa pixel khi size - nh lẻ, và sai lệch đó không bao giờ tìm ra bằng mắt.
    return canvas, (r, r, float(left), float(top))


def apply_meta_to_boxes(boxes, meta):
    """Kéo nhãn từ hệ toạ độ ảnh gốc sang hệ ảnh đã letterbox.

    Dùng lúc huấn luyện: ảnh bị co và đệm thì nhãn phải đi theo, nếu không mô hình
    học sai vị trí.

    Args:
        boxes: [N, 4] định dạng xyxy trên ảnh gốc.
        meta: bộ bốn số do resize_and_pad trả về.
    """
    if len(boxes) == 0:
        return boxes
    rx, ry, px, py = meta
    out = np.asarray(boxes, dtype=np.float32).copy()
    # 0::2 là cột 0 và 2 = hai toạ độ x; 1::2 là cột 1 và 3 = hai toạ độ y. Lát cắt
    # này chỉ đúng vì thứ tự hộp là x-y-x-y xen kẽ.
    out[:, 0::2] = out[:, 0::2] * rx + px
    out[:, 1::2] = out[:, 1::2] * ry + py
    return out


def invert_boxes(boxes, meta):
    """Trả hộp dự đoán từ hệ ảnh đã letterbox về toạ độ ảnh gốc.

    Phép nghịch của apply_meta_to_boxes. Bộ chấm đòi toạ độ trên ảnh gốc, nên bỏ
    bước này thì mọi hộp lệch đúng bằng lượng đệm và mAP tụt về gần 0.

    Args:
        boxes: tensor [N, 4] xyxy trong hệ ảnh vuông đã letterbox.
        meta: bộ bốn số do resize_and_pad trả về.
    """
    if len(boxes) == 0:
        return boxes
    rx, ry, px, py = meta
    boxes = boxes.clone()
    # Thứ tự KHÔNG đảo được: trừ đệm trước rồi mới chia hệ số. Vì `p` được cộng vào
    # sau khi đã co, nó là khoảng cách trong hệ ảnh vuông và chưa từng bị nhân bởi
    # `r`. Viết nhầm thành x/r - p vẫn cho kết quả đúng trên ảnh 640x480 (r = 1,
    # px = 0) nhưng lệch gần 20 px trên ảnh không vuông.
    boxes[:, 0::2] = (boxes[:, 0::2] - px) / rx
    boxes[:, 1::2] = (boxes[:, 1::2] - py) / ry
    return boxes


def to_normalized_tensor(image):
    """Đổi ảnh RGB dạng numpy HWC sang tensor CHW đã chuẩn hoá theo ImageNet."""
    # ascontiguousarray: sau cv2.flip hoặc lát cắt ngược, mảng numpy có thể mang
    # stride âm và torch.from_numpy sẽ ném lỗi.
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255.0)
    # view(3, 1, 1) để broadcasting trừ/chia đúng theo từng kênh màu.
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    # Các phép có gạch dưới làm tại chỗ, không cấp phát tensor mới.
    return tensor.sub_(mean).div_(std)


def preprocess_bgr(img_bgr, size, mode='letterbox'):
    """Toàn bộ đường tiền xử lý lúc suy luận: BGR của OpenCV -> tensor + meta."""
    # OpenCV đọc ảnh ra BGR còn backbone pretrained mong RGB. Quên dòng này thì hai
    # kênh đỏ và xanh dương hoán vị hoàn toàn: mô hình vẫn chạy, vẫn hội tụ, chỉ
    # kém đi đáng kể mà không có lỗi nào báo ra.
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    canvas, meta = resize_and_pad(rgb, size, mode=mode)
    return to_normalized_tensor(canvas), meta


def box_candidates(boxes_before, boxes_after, min_side=4.0, min_area_ratio=0.3,
                   max_aspect=20.0):
    """Lọc bỏ những hộp bị augmentation làm hỏng.

    Cắt ảnh hoặc biến đổi affine có thể để lại một mẩu vụn của vật, hoặc một hộp
    dài ngoẵng. Học từ những hộp đó là học nhiễu.

    Args:
        boxes_before: [N, 4] hộp trước biến đổi. boxes_after: [N, 4] sau biến đổi.
        min_side: cạnh ngắn nhất còn chấp nhận, tính bằng pixel.
        min_area_ratio: phải giữ lại ít nhất bấy nhiêu phần diện tích ban đầu.
        max_aspect: tỉ lệ dài/rộng tối đa.

    Returns:
        Mảng bool [N] — True là giữ lại.
    """
    if len(boxes_after) == 0:
        return np.zeros(0, dtype=bool)
    b0 = np.asarray(boxes_before, dtype=np.float32)
    b1 = np.asarray(boxes_after, dtype=np.float32)
    # maximum(..., 1e-6) tránh chia cho 0 với hộp suy biến.
    w0 = np.maximum(b0[:, 2] - b0[:, 0], 1e-6)
    h0 = np.maximum(b0[:, 3] - b0[:, 1], 1e-6)
    w1 = b1[:, 2] - b1[:, 0]
    h1 = b1[:, 3] - b1[:, 1]
    # Lấy max của hai chiều để bắt cả hộp quá dẹt lẫn hộp quá cao.
    aspect = np.maximum(w1 / np.maximum(h1, 1e-6), h1 / np.maximum(w1, 1e-6))
    area_ratio = (w1 * h1) / (w0 * h0)
    return (w1 > min_side) & (h1 > min_side) & (area_ratio > min_area_ratio) & (aspect < max_aspect)
