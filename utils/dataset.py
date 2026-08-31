"""Đọc dữ liệu và dựng batch cho huấn luyện.

Thứ tự các bước trong __getitem__ được chọn có chủ đích và không đảo được:

    đọc ảnh + nhãn  ->  (mosaic nếu bật)  ->  augmentation  ->  cutout
    ->  letterbox về img_size  ->  kéo nhãn theo meta  ->  lọc hộp hỏng

Letterbox nằm SAU augmentation vì các phép xoay/dịch cần làm trên ảnh gốc; nếu
letterbox trước thì phép xoay sẽ xoay cả vùng đệm và tạo ra viền lạ.
"""
import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.augmentations import (get_train_transforms, get_val_transforms,
                                 get_mosaic_transforms, cutout)
from utils.misc import IMG_SIZE, CLASSES
from utils.preprocess import (resize_and_pad, apply_meta_to_boxes, to_normalized_tensor,
                              box_candidates, PAD_VALUE)

# DataLoader đã chạy đa tiến trình rồi; để OpenCV tự mở thêm luồng nữa thì các
# worker giành nhau CPU và tổng thông lượng giảm.
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}


class DetectionDataset(Dataset):
    """Đọc annotation dạng JSON của đề và sinh mẫu đã sẵn sàng cho mạng.

    Args:
        annotation_path: đường dẫn train.json hoặc val.json.
        image_dir: thư mục chứa ảnh.
        is_train: bật augmentation và mosaic. Tắt thì chỉ letterbox.
        cache_in_ram: giữ JPEG đã nén trong RAM để khỏi đọc đĩa mỗi epoch.
        mosaic_prob: xác suất dùng ảnh ghép 4 tấm.
        resize_mode: 'letterbox' hoặc 'square'.
        cutout_prob: xác suất khoét lỗ ngẫu nhiên.
    """

    def __init__(self, annotation_path, image_dir, img_size=IMG_SIZE, is_train=True,
                 cache_in_ram=False, mosaic_prob=1.0, resize_mode='letterbox',
                 cutout_prob=0.0):
        self.image_dir = image_dir
        self.img_size = img_size
        self.is_train = is_train
        self.cache_in_ram = cache_in_ram
        self.resize_mode = resize_mode
        # Mọi phép tăng cường đều bị ép tắt khi không phải tập train, để tập kiểm
        # định giữ nguyên qua các epoch và số đo so sánh được với nhau.
        self.mosaic_prob = mosaic_prob if is_train else 0.0
        self.use_mosaic = self.mosaic_prob > 0.0
        self.cutout_prob = cutout_prob if is_train else 0.0
        self.transforms = get_train_transforms(img_size) if is_train else get_val_transforms(img_size)
        self.mosaic_transforms = get_mosaic_transforms(img_size) if is_train else None
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.images = data.get('images', [])
        # Đảo annotation thành dict theo image_id: tra cứu O(1) thay vì quét cả danh
        # sách ở mỗi lần lấy mẫu. Khởi tạo sẵn khoá rỗng cho mọi ảnh, nên ảnh không
        # có vật nào vẫn là mẫu hợp lệ (mô hình cần học cả những ảnh trống).
        self.annotations = {img['id']: [] for img in self.images}
        for ann in data.get('annotations', []):
            if ann['image_id'] in self.annotations:
                self.annotations[ann['image_id']].append(ann)
        self.cached = {}
        if self.cache_in_ram:
            split = "Train" if is_train else "Val"
            print(f"[{split}] Caching {len(self.images)} encoded images in RAM...")
            for info in self.images:
                path = os.path.join(self.image_dir, info['id'])
                try:
                    # Giữ JPEG còn NÉN chứ không phải mảng pixel: 7500 ảnh ở dạng nén
                    # chỉ vài trăm MB, còn giải nén sẵn thì vượt chục GB.
                    with open(path, 'rb') as f:
                        self.cached[info['id']] = np.frombuffer(f.read(), dtype=np.uint8)
                except OSError:
                    pass
            mb = sum(a.nbytes for a in self.cached.values()) / 1e6
            print(f"[{split}] Cached {len(self.cached)} images ({mb:.0f} MB).")

    def set_mosaic(self, enable):
        """Bật/tắt mosaic giữa chừng.

        train.py tắt mosaic ở những epoch cuối: ảnh ghép giúp mô hình học nhanh giai
        đoạn đầu nhưng khác phân phối ảnh thật, nên gần cuối phải cho mô hình quen
        lại với ảnh nguyên vẹn.
        """
        self.use_mosaic = bool(enable) and self.is_train

    def __len__(self):
        return len(self.images)

    def _load(self, idx):
        """Đọc một ảnh và nhãn của nó, đã đổi sang RGB.

        Returns:
            (image RGB, boxes xyxy, labels chỉ số lớp, image_id)
        """
        info = self.images[idx]
        img_id = info['id']
        if img_id in self.cached:
            image = cv2.imdecode(self.cached[img_id], cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(os.path.join(self.image_dir, img_id))
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {img_id}")
        # BGR -> RGB ngay tại đây, một lần duy nhất, để mọi khâu phía sau chỉ làm
        # việc với RGB đúng như backbone pretrained mong đợi.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes, labels = [], []
        for ann in self.annotations[img_id]:
            bbox = ann.get('bbox')
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            # Bỏ hộp suy biến ngay từ đầu: hộp mỏng hơn 1 px cho diện tích ~0 và làm
            # IoU trong assigner ra giá trị vô nghĩa.
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(CLASS_TO_IDX[ann['class']])
        return image, boxes, labels, img_id

    def _load_mosaic(self, idx):
        """Ghép 4 ảnh vào một khung 2s x 2s rồi thu nhỏ về s x s.

        Mosaic tạo ra rất nhiều vật nhỏ và nhiều vật bị cắt ở mép — đúng hai tình
        huống mà bộ dò hay hỏng. Nó cũng làm mỗi mẫu chứa tới 4 ảnh nên số vật trên
        một batch tăng mạnh, giúp assigner có nhiều ô positive hơn để học.
        """
        s = self.img_size
        # Ảnh gốc luôn đứng đầu, ba ảnh kia lấy ngẫu nhiên; nhờ vậy mỗi ảnh trong tập
        # vẫn được nhìn ít nhất một lần mỗi epoch.
        indices = [idx] + random.choices(range(len(self.images)), k=3)
        # Tâm ghép lệch ngẫu nhiên trong khoảng giữa, nên tỉ lệ diện tích bốn ảnh
        # khác nhau mỗi lần.
        xc = int(random.uniform(s * 0.5, s * 1.5))
        yc = int(random.uniform(s * 0.5, s * 1.5))
        canvas = np.full((s * 2, s * 2, 3), PAD_VALUE, dtype=np.uint8)
        # Giữ cả hộp CHƯA cắt và hộp ĐÃ cắt: box_candidates cần cả hai để biết một
        # vật đã mất bao nhiêu phần diện tích khi bị mép khung xén.
        raw_boxes, clipped_boxes, out_labels = [], [], []
        for i, index in enumerate(indices):
            img, boxes, labels, _ = self._load(index)
            h, w = img.shape[:2]
            r = s / max(h, w)
            if r != 1:
                img = cv2.resize(img, (max(1, int(w * r)), max(1, int(h * r))),
                                 interpolation=cv2.INTER_LINEAR)
            h, w = img.shape[:2]
            # Bốn nhánh = bốn góc quanh tâm (xc, yc). Mỗi nhánh tính hai cặp toạ độ:
            # (x1a..y2a) là vùng đích trên canvas, (x1b..y2b) là vùng nguồn trên ảnh.
            # Ảnh bị xén ở phía quay vào tâm khi nó lớn hơn ô được chia.
            if i == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
            if x2a <= x1a or y2a <= y1a:
                continue
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            # Độ lệch giữa hệ toạ độ ảnh nguồn và hệ canvas.
            padw, padh = x1a - x1b, y1a - y1b
            for bbox, label in zip(boxes, labels):
                b = [bbox[0] * r + padw, bbox[1] * r + padh,
                     bbox[2] * r + padw, bbox[3] * r + padh]
                raw_boxes.append(b)
                clipped_boxes.append([
                    min(max(b[0], 0.0), s * 2.0), min(max(b[1], 0.0), s * 2.0),
                    min(max(b[2], 0.0), s * 2.0), min(max(b[3], 0.0), s * 2.0)])
                out_labels.append(label)
        canvas = cv2.resize(canvas, (s, s), interpolation=cv2.INTER_LINEAR)
        if not clipped_boxes:
            return canvas, [], []
        # Nhân 0.5 vì canvas 2s vừa bị thu về s; hộp phải co theo đúng hệ số đó.
        raw = np.asarray(raw_boxes, dtype=np.float32) * 0.5
        clipped = np.asarray(clipped_boxes, dtype=np.float32) * 0.5
        keep = box_candidates(raw, clipped)
        return canvas, clipped[keep].tolist(), [l for l, k in zip(out_labels, keep) if k]

    def __getitem__(self, idx):
        """Trả về (tensor ảnh đã chuẩn hoá, dict nhãn).

        Dict nhãn mang theo 'meta' và 'orig_size' để khâu đánh giá đưa được hộp về
        toạ độ ảnh gốc, đúng như lúc suy luận thật.
        """
        mosaic = self.use_mosaic and random.random() < self.mosaic_prob
        if mosaic:
            image, boxes, labels = self._load_mosaic(idx)
            img_id = self.images[idx]['id']
            pipeline = self.mosaic_transforms
            # Mosaic đã tự đưa ảnh về đúng img_size nên không cần letterbox lần nữa.
            source_meta = None
        else:
            image, boxes, labels, img_id = self._load(idx)
            pipeline = self.transforms
            source_meta = 'resize'
        out = pipeline(image=image, bboxes=boxes, class_labels=labels)
        image, boxes, labels = out['image'], out['bboxes'], out['class_labels']
        if self.cutout_prob > 0.0:
            image, boxes, labels = cutout(
                image, list(boxes), list(labels), prob=self.cutout_prob,
                rng=np.random.default_rng(random.getrandbits(63)))
        orig_h, orig_w = image.shape[:2]
        if source_meta is None:
            # meta đơn vị: không co, không đệm.
            meta = (1.0, 1.0, 0.0, 0.0)
        else:
            image, meta = resize_and_pad(image, self.img_size, mode=self.resize_mode)
        if len(boxes):
            boxes = apply_meta_to_boxes(np.asarray(boxes, dtype=np.float32), meta)
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, self.img_size)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, self.img_size)
            # Lọc lại lần cuối sau khi kẹp: một hộp nằm gần hết ngoài khung có thể bị
            # kẹp thành hộp bề rộng 0.
            wh_ok = ((boxes[:, 2] - boxes[:, 0]) > 1.0) & ((boxes[:, 3] - boxes[:, 1]) > 1.0)
            boxes, labels = boxes[wh_ok], [l for l, k in zip(labels, wh_ok) if k]
        if len(boxes):
            boxes_t = torch.as_tensor(np.asarray(boxes, dtype=np.float32))
            labels_t = torch.as_tensor(np.asarray(labels, dtype=np.int64))
        else:
            # Ảnh không còn vật nào vẫn phải trả tensor rỗng ĐÚNG SHAPE, nếu không
            # collate và assigner sẽ vỡ khi gặp mẫu trống.
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
        return to_normalized_tensor(image), {
            'boxes': boxes_t,
            'labels': labels_t,
            'image_id': str(img_id),
            'orig_size': (int(orig_h), int(orig_w)),
            'meta': tuple(float(v) for v in meta),
        }


def collate_fn(batch):
    """Gộp mẫu thành batch.

    Ảnh xếp chồng được vì đã cùng kích thước sau letterbox, nhưng nhãn thì KHÔNG —
    mỗi ảnh có số vật khác nhau. Nên nhãn giữ nguyên dạng danh sách dict, và
    DetectionLoss tự đệm về cùng chiều khi cần.
    """
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]
