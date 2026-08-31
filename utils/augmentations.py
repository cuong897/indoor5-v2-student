"""Tăng cường dữ liệu lúc huấn luyện.

Đây là ranh giới thư viện rõ ràng nhất trong dự án: albumentations CHỈ được dùng ở
đây, và chỉ cho các phép biến đổi ảnh. Không phép nào trong file này đổi kích thước
ảnh — việc đó thuộc về utils.preprocess.resize_and_pad, để đường huấn luyện và
đường suy luận dùng chung đúng một hàm letterbox.

`cutout` tự viết vì albumentations không có bản nào bỏ hộp bị che quá nhiều.
"""
import numpy as np

import albumentations as A

# pascal_voc = [x_min, y_min, x_max, y_max] theo pixel tuyệt đối — trùng với định
# dạng nhãn của đề nên không cần quy đổi.
BBOX_PARAMS = dict(format='pascal_voc', label_fields=['class_labels'])

PAD_VALUE = 114


def cutout(image, boxes, labels, prob=0.0, num_holes=(1, 3), hole_frac=(0.04, 0.12),
           max_erased=0.6, rng=None):
    """Khoét vài mảng chữ nhật khỏi ảnh, và bỏ nhãn của vật bị che quá nhiều.

    Cutout buộc mô hình dựa vào nhiều phần của vật thay vì một chi tiết dễ nhận.
    Phần quan trọng là vế sau: nếu che gần hết cái ghế mà vẫn giữ nhãn "ghế", mô
    hình bị dạy rằng một mảng xám cũng là ghế.

    Args:
        image: ảnh HWC, không bị sửa tại chỗ.
        boxes: danh sách hộp xyxy. labels: nhãn tương ứng.
        prob: xác suất áp dụng; <= 0 thì trả nguyên đầu vào.
        num_holes: khoảng (min, max) số lỗ.
        hole_frac: khoảng tỉ lệ cạnh lỗ so với cạnh ảnh.
        max_erased: tỉ lệ diện tích bị che tối đa mà vật còn được giữ nhãn.
        rng: numpy Generator; None thì không làm gì (giữ tính tái lập).

    Returns:
        (image, boxes, labels) đã lọc.
    """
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
        # Khoét bằng 114 chứ không phải 0, cùng lý do với PAD_VALUE của letterbox:
        # sau chuẩn hoá thì vùng này gần 0, tức "không có tín hiệu".
        image[y:y + hh, x:x + hw] = PAD_VALUE
        holes.append((x, y, x + hw, y + hh))
    if not holes or len(boxes) == 0:
        return image, boxes, labels
    keep = []
    for box in boxes:
        bx1, by1, bx2, by2 = (float(v) for v in box)
        area = max((bx2 - bx1) * (by2 - by1), 1e-6)
        # Dựng mặt nạ theo hệ toạ độ CỦA RIÊNG hộp rồi tô phần giao với từng lỗ.
        # Làm vậy để hai lỗ chồng lên nhau không bị đếm diện tích hai lần.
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
    """Bộ biến đổi cho ảnh huấn luyện đơn lẻ (không mosaic).

    Lật ngang là phép đề bắt buộc phải có. Những phép còn lại nhắm vào biến thiên
    thật của ảnh chụp trong nhà: máy hơi nghiêng, ánh sáng đèn khác nhau, ảnh nhiễu
    hoặc hơi nhoè.

    `min_visibility=0.25` và `min_area=16` để albumentations tự bỏ những hộp bị
    biến đổi đẩy gần hết ra ngoài khung.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        # border_mode=0 + fill=114: phần trống do xoay/dịch được lấp cùng màu với
        # vùng đệm letterbox, nên mô hình chỉ phải học một loại "vùng rỗng".
        A.Affine(translate_percent=(-0.06, 0.06), scale=(0.85, 1.15), rotate=(-8, 8),
                 border_mode=0, fill=114, fill_mask=0, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=25, p=0.4),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.15),
        # Nhiễu và nhoè loại trừ nhau, và để xác suất thấp: chúng làm khó bài toán
        # chứ không tạo thêm biến thiên có thật.
        A.OneOf([
            A.GaussNoise(std_range=(0.01, 0.05), p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.10),
    ], bbox_params=A.BboxParams(min_visibility=0.25, min_area=16, **BBOX_PARAMS))


def get_mosaic_transforms(img_size=640):
    """Bộ biến đổi nhẹ hơn, dùng cho ảnh ghép mosaic.

    Mosaic đã tự nó là một phép tăng cường mạnh (bốn ảnh, bốn tỉ lệ, nhiều vật bị
    cắt ở mép), nên bỏ Affine và giảm biên độ màu để không chồng chất quá đà.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=25, val_shift_limit=20, p=0.3),
    ], bbox_params=A.BboxParams(min_visibility=0.25, min_area=16, **BBOX_PARAMS))


def get_val_transforms(img_size=640):
    """Không biến đổi gì — tập kiểm định phải giữ nguyên để so sánh giữa các epoch.

    Vẫn trả về một A.Compose rỗng thay vì None, để dataset dùng chung một đường mã
    cho cả train lẫn val. `min_visibility=0.0` để không hộp nhãn nào bị loại.
    """
    return A.Compose([], bbox_params=A.BboxParams(min_visibility=0.0, **BBOX_PARAMS))
