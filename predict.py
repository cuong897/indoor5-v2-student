"""Suy luận: đọc thư mục ảnh, xuất predictions.json đúng định dạng đề.

Lệnh bắt buộc của đề:

    python predict.py --image_dir /path/to/images --output predictions.json

File này cố ý giữ phụ thuộc ở mức tối thiểu — chỉ torch, torchvision, opencv,
numpy, tqdm và thư viện chuẩn. Không import albumentations (chỉ cần lúc huấn
luyện), và tải trọng số bằng urllib chứ không phải requests hay gdown, nên đường
suy luận không phụ thuộc gói nào phải cài thêm.

Kiến trúc mô hình được suy ra từ chính file trọng số, nên người chấm không cần
truyền thêm tham số nào.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request

import cv2
import torch
from tqdm import tqdm

from utils.detector import SimpleDetector, infer_arch_from_state_dict
from utils.misc import CLASSES
from utils.nms import decode_all_predictions, per_class_nms, weighted_box_fusion
from utils.preprocess import preprocess_bgr

# Giới hạn số luồng: máy chấm có thể nhiều nhân, mà quá nhiều luồng cho tensor nhỏ
# thì chi phí đồng bộ lớn hơn phần tính được.
torch.set_num_threads(min(8, os.cpu_count() or 8))
cv2.setNumThreads(0)

# Nguồn tải trọng số. Cho phép ghi đè bằng biến môi trường để đổi nguồn mà không
# phải sửa mã.
MODEL_URL = os.environ.get(
    'MODEL_URL',
    'https://github.com/cuong897/indoor5-detector/releases/download/v1.0/best.pth')

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
# File .pth của PyTorch thực chất là một zip, nên bắt đầu bằng chữ ký zip.
TORCH_MAGIC = b'PK\x03\x04'


def parse_args():
    """Tham số dòng lệnh. Mọi giá trị mặc định đều là cấu hình đã cho mAP tốt nhất."""
    p = argparse.ArgumentParser(description="Indoor-5 object detection inference")
    p.add_argument('--image_dir', type=str, required=True)
    p.add_argument('--output', type=str, default='predictions.json')
    p.add_argument('--model_path', type=str, default='./models/best.pth')
    p.add_argument('--model_url', type=str, default=MODEL_URL)
    p.add_argument('--img_size', type=int, default=0, help='0 = use the checkpoint value')
    p.add_argument('--resize_mode', type=str, default='', choices=['', 'letterbox', 'square'])
    # 0.01 chứ không phải 0.5: mAP là chỉ số xếp hạng, hộp điểm thấp nằm cuối danh
    # sách thì vô hại, nhưng lọc mất nó là mất recall vĩnh viễn.
    p.add_argument('--conf_thresh', type=float, default=0.01)
    p.add_argument('--nms_thresh', type=float, default=0.45)
    p.add_argument('--fuse_iou', type=float, default=0.60, help='IoU for clustering boxes across TTA views (TTA only)')
    p.add_argument('--agree_power', type=float, default=0.75, help='Exponent on the TTA agreement factor; 1.0 = full demotion')
    p.add_argument('--max_detections', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--no_tta', action='store_true', help='Score a single view instead of fusing flip + 5 scales')
    p.add_argument('--tta_scales', type=str, default='1.0,0.6,0.8,1.25,1.5')
    p.add_argument('--nms_impl', type=str, default='greedy', choices=['greedy', 'torchvision'])
    p.add_argument('--device', type=str, default='')
    return p.parse_args()


def download_weights(path, url):
    """Tải trọng số về nếu chưa có — cơ chế đề bắt buộc phải có.

    Tải vào file tạm rồi mới os.replace sang tên thật, nên nếu mạng đứt giữa chừng
    sẽ không để lại một best.pth hỏng mà lần chạy sau tưởng là hợp lệ.

    Raises:
        RuntimeError: khi tải về được nhưng không phải checkpoint PyTorch — hay gặp
            khi URL trả về trang HTML "đang chuyển hướng" thay vì file thật.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    print(f"Weights not found at {path}; downloading from {url}", flush=True)
    # Một số máy chủ từ chối yêu cầu không có User-Agent.
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    fd, tmp = tempfile.mkstemp(dir=directory, suffix='.part')
    os.close(fd)
    try:
        # copyfileobj chép theo khối, không nạp cả 131 MB vào RAM.
        with urllib.request.urlopen(request, timeout=300) as response, open(tmp, 'wb') as out:
            shutil.copyfileobj(response, out)
        size = os.path.getsize(tmp)
        with open(tmp, 'rb') as f:
            magic = f.read(4)
        if magic != TORCH_MAGIC:
            raise RuntimeError(
                f"downloaded {size} bytes but the file is not a PyTorch checkpoint "
                f"(magic {magic!r}). The URL most likely served an HTML page - use a "
                f"direct-download link such as a GitHub release asset.")
        os.replace(tmp, path)
        print(f"Downloaded {size / 1e6:.1f} MB to {path}", flush=True)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_model(path, device):
    """Nạp checkpoint và dựng lại đúng kiến trúc đã huấn luyện.

    Chấp nhận hai dạng file: state_dict trần, hoặc dict có thêm siêu dữ liệu
    (img_size, resize_mode, levels...) do train.py lưu kèm.

    Returns:
        (model đã .eval(), dict siêu dữ liệu — rỗng nếu checkpoint là state_dict trần)
    """
    # weights_only=True: chỉ nạp tensor, không cho phép unpickle mã tuỳ ý.
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    meta = {}
    # Phân biệt hai dạng: state_dict trần thì mọi giá trị đều là tensor.
    if isinstance(ckpt, dict) and not any(torch.is_tensor(v) for v in ckpt.values()):
        meta = {k: v for k, v in ckpt.items() if not k.endswith('state_dict')}
        # Ưu tiên trọng số EMA nếu có — bản trung bình trượt thường tốt hơn bản thô.
        state = ckpt.get('model_state_dict') or ckpt.get('ema_state_dict')
        if state is None:
            raise RuntimeError(f"No weights found in {path}")
    else:
        state = ckpt
    levels, num_convs, use_obj, backbone = infer_arch_from_state_dict(state)
    # Siêu dữ liệu đáng tin hơn suy đoán, nếu có.
    if 'levels' in meta:
        levels = tuple(int(v) for v in meta['levels'])
    # pretrained_backbone=False: sắp ghi đè toàn bộ trọng số nên tải ImageNet là phí.
    model = SimpleDetector(num_classes=len(CLASSES), pretrained_backbone=False,
                           levels=levels, num_convs=num_convs, use_obj=use_obj,
                           backbone=backbone)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"Loaded with {len(missing)} missing / {len(unexpected)} unexpected tensors.")
    return model.to(device).eval(), meta


@torch.no_grad()
def detect_batch(model, images_bgr, size, resize_mode, args, device):
    """Chạy suy luận cho một batch ảnh, có Test-Time Augmentation.

    TTA ở đây là 5 tỉ lệ x 2 chiều lật = 10 lượt nhìn cho mỗi ảnh. Mỗi lượt chạy NMS
    riêng, rồi toàn bộ được hợp nhất bằng Weighted Box Fusion. Đây là nguồn gốc phần
    lớn chênh lệch mAP 0.5074 -> 0.5763.

    Args:
        images_bgr: danh sách ảnh BGR do cv2.imread trả về.
        size: cạnh cơ sở; mỗi tỉ lệ TTA nhân vào rồi làm tròn về bội của 32.

    Returns:
        Danh sách (boxes, scores, labels) theo từng ảnh, toạ độ đã ở hệ ảnh gốc.
    """
    scales = [1.0]
    flips = [False]
    if not args.no_tta:
        scales = [float(s) for s in args.tta_scales.split(',') if s.strip()]
        flips = [False, True]
    per_image = [([], [], []) for _ in images_bgr]
    n_views = len(scales) * len(flips)
    for scale in scales:
        # Làm tròn về bội của 32 vì backbone giảm mẫu 5 lần; kích thước lệch chuẩn sẽ
        # cho lưới lẻ và phép cộng trong PANet hỏng.
        view_size = max(64, int(round(size * scale / 32)) * 32)
        tensors, metas = [], []
        for img in images_bgr:
            # Mỗi tỉ lệ có view_size khác nhau nên meta cũng khác — phải giữ riêng
            # cho từng lượt, dùng nhầm biên lai là hộp lệch.
            tensor, meta = preprocess_bgr(img, view_size, mode=resize_mode)
            tensors.append(tensor)
            metas.append(meta)
        batch = torch.stack(tensors).to(device)
        for flip in flips:
            # dims=[3] là chiều rộng của tensor [B, C, H, W].
            inp = torch.flip(batch, dims=[3]) if flip else batch
            decoded = decode_all_predictions(model(inp), model.strides, view_size,
                                             num_classes=len(CLASSES))
            for i, dec in enumerate(decoded):
                boxes, scores, labels = per_class_nms(
                    dec['boxes'], dec['scores'], num_classes=len(CLASSES),
                    conf_thresh=args.conf_thresh, iou_thresh=args.nms_thresh,
                    max_detections=args.max_detections, impl=args.nms_impl)
                if boxes.numel() == 0:
                    continue
                if flip:
                    # Gỡ phép lật: cạnh TRÁI thành cạnh PHẢI, nên x1 mới lấy từ x2 cũ.
                    # Viết x1 = view_size - x1 sẽ cho hộp lộn ngược. .clone() là bắt
                    # buộc, nếu không dòng thứ hai đọc phải giá trị đã bị dòng đầu đổi.
                    x1 = view_size - boxes[:, 2].clone()
                    x2 = view_size - boxes[:, 0].clone()
                    boxes[:, 0], boxes[:, 2] = x1, x2
                # Đưa về toạ độ ảnh gốc: trừ đệm TRƯỚC rồi mới chia hệ số co.
                rx, ry, px, py = metas[i]
                boxes[:, 0::2] = (boxes[:, 0::2] - px) / rx
                boxes[:, 1::2] = (boxes[:, 1::2] - py) / ry
                per_image[i][0].append(boxes)
                per_image[i][1].append(scores)
                per_image[i][2].append(labels)
    out = []
    for boxes_list, scores_list, labels_list in per_image:
        if not boxes_list:
            out.append((torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long)))
        elif n_views == 1:
            # Một lượt duy nhất thì không có gì để hợp nhất.
            out.append((boxes_list[0], scores_list[0], labels_list[0]))
        else:
            out.append(weighted_box_fusion(boxes_list, scores_list, labels_list,
                                           iou_thresh=args.fuse_iou, n_models=n_views,
                                           max_detections=args.max_detections,
                                           agree_power=args.agree_power))
    return out


def main():
    """Điểm vào: kiểm tra đầu vào, nạp mô hình, chạy theo batch, ghi JSON."""
    args = parse_args()
    if not os.path.isdir(args.image_dir):
        print(f"ERROR: --image_dir is not a directory: {args.image_dir}", file=sys.stderr)
        raise SystemExit(2)
    if not os.path.exists(args.model_path):
        try:
            download_weights(args.model_path, args.model_url)
        except Exception as exc:
            print(f"ERROR: could not obtain model weights: {exc}", file=sys.stderr)
            print("Set --model_path to a local checkpoint or --model_url / $MODEL_URL "
                  "to a direct-download link.", file=sys.stderr)
            return 1
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(args.model_path, device)
    # Tham số dòng lệnh thắng, rồi tới siêu dữ liệu trong checkpoint, cuối cùng mới
    # tới giá trị mặc định — nên chạy đúng cấu hình đã huấn luyện mà không cần khai.
    size = args.img_size or int(meta.get('img_size', 640))
    resize_mode = args.resize_mode or str(meta.get('resize_mode', 'letterbox'))
    print(f"Model: strides={model.strides}  img_size={size}  resize={resize_mode}  "
          f"device={device}  tta={not args.no_tta}")
    # sorted để kết quả ổn định giữa các lần chạy và giữa các hệ điều hành.
    files = sorted(f for f in os.listdir(args.image_dir)
                   if os.path.isfile(os.path.join(args.image_dir, f))
                   and f.lower().endswith(IMAGE_EXTS))
    print(f"Found {len(files)} images in {args.image_dir}")
    predictions = []
    for start in tqdm(range(0, len(files), args.batch_size), desc="Predicting"):
        chunk = files[start:start + args.batch_size]
        images, ids, sizes = [], [], []
        for name in chunk:
            img = cv2.imread(os.path.join(args.image_dir, name))
            if img is None:
                # Ảnh hỏng vẫn phải có mục trong kết quả với boxes rỗng, đúng yêu cầu
                # của đề; bỏ hẳn ảnh sẽ làm bộ chấm báo thiếu.
                predictions.append({'image_id': name, 'boxes': []})
                continue
            images.append(img)
            ids.append(name)
            sizes.append(img.shape[:2])
        if not images:
            continue
        for name, (orig_h, orig_w), (boxes, scores, labels) in zip(
                ids, sizes, detect_batch(model, images, size, resize_mode, args, device)):
            entry = {'image_id': name, 'boxes': []}
            for j in range(len(boxes)):
                b = boxes[j].tolist()
                # Kẹp lần cuối ngay trước khi ghi: bộ chấm từ chối hộp nằm ngoài ảnh
                # hoặc hộp có x2 <= x1. Lặp lại logic của clip_boxes ở đây để bảo đảm
                # không có đường nào lọt qua mà chưa được kẹp.
                x1 = max(0.0, min(b[0], orig_w - 1.0))
                y1 = max(0.0, min(b[1], orig_h - 1.0))
                x2 = max(x1 + 1.0, min(b[2], float(orig_w)))
                y2 = max(y1 + 1.0, min(b[3], float(orig_h)))
                entry['boxes'].append({
                    'class': CLASSES[int(labels[j])],
                    # Đề đòi confidence trong đoạn [0, 1]; làm tròn để file gọn hơn
                    # mà không ảnh hưởng thứ hạng.
                    'confidence': round(min(max(float(scores[j]), 0.0), 1.0), 5),
                    'bbox': [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                })
            predictions.append(entry)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False)
    total = sum(len(p['boxes']) for p in predictions)
    print(f"Wrote {len(predictions)} image entries ({total} boxes) to {args.output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
