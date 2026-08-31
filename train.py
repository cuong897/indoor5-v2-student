"""Vòng huấn luyện: nơi mọi mảnh gặp nhau.

Lệnh bắt buộc của đề:

    python train.py --train_data ./public/annotations/train.json \\
      --val_data ./public/annotations/val.json --image_dir ./public/train/images \\
      --val_image_dir ./public/val/images --checkpoint_dir ./models/

Ba cơ chế đáng chú ý ngoài vòng lặp thông thường:

1. **Bảo vệ best.pth** — nếu checkpoint_dir đã có best.pth, nó được đổi tên thành
   best.prev-<dấu thời gian> trước khi chạy, nên một lượt huấn luyện lỡ tay không
   xoá được kết quả tốt đã có.

2. **Chốt chặn theo đường cơ sở** — so mAP với một lượt chạy trước ở cùng epoch và
   tự huỷ nếu tụt quá xa. Lượt resnet50 100 epoch đã thua đường cơ sở ngay từ epoch
   22 mà vẫn chạy tiếp 78 epoch nữa; không epoch nào cứu lại được.

3. **Đánh giá bằng chính bộ chấm của đề** — gọi public/tools/evaluate_predictions.py
   qua subprocess thay vì tự cài mAP, nên con số trong log là con số thật.
"""
import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

# Windows mặc định cp1252 cho luồng ra, nên ký tự ngoài bảng đó sẽ ném
# UnicodeEncodeError giữa lúc in log. Ép UTF-8 ngay từ đầu.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8')
        except Exception:
            pass

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.backbone import RESNET_SPECS
from utils.detector import SimpleDetector, infer_arch_from_state_dict
from utils.dataset import DetectionDataset, collate_fn
from utils.losses import DetectionLoss
from utils.misc import CLASSES
from utils.nms import post_process

torch.set_num_threads(min(8, os.cpu_count() or 8))

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
# p3 bỏ tầng stride 4: tầng đó chiếm phần lớn chi phí tính toán mà chỉ sinh ~3,5%
# số hộp. p2 giữ lại để so sánh.
LEVEL_PRESETS = {'p2': (0, 1, 2, 3), 'p3': (1, 2, 3)}


class ModelEMA:
    """Bản sao mô hình cập nhật bằng trung bình trượt luỹ thừa.

    Trọng số tức thời dao động theo từng batch. Bản trung bình trượt mượt hơn và
    thường cho mAP cao hơn vài phần trăm mà không tốn thêm chút huấn luyện nào —
    nên chính EMA mới là thứ được lưu vào best.pth và đem đi chấm.

    Args:
        decay: hệ số giữ lại, càng gần 1 càng mượt và càng chậm bắt kịp.
        tau: hằng số làm nóng. Ở những bước đầu, EMA chưa có gì đáng giữ nên hệ số
            được kéo xuống thấp để nó bám sát mô hình; càng về sau càng tiến tới
            `decay`.
    """

    def __init__(self, model, decay=0.9998, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        self.updates = 0
        self.decay_fn = lambda x: decay * (1.0 - math.exp(-x / tau))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        """Kéo bản EMA về phía mô hình hiện tại một chút."""
        self.updates += 1
        d = self.decay_fn(self.updates)
        for ema_p, model_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(d).add_(model_p.detach(), alpha=1.0 - d)
        # Buffer (thống kê BatchNorm) thì CHÉP THẲNG chứ không trung bình: chúng vốn
        # đã là trung bình trượt, làm trung bình lần nữa sẽ khiến chúng đóng băng.
        for v_e, v_m in zip(self.ema.buffers(), model.buffers()):
            v_e.copy_(v_m)


def lr_multiplier(step, total_steps, warmup_steps, final_ratio=0.01):
    """Lịch học: tăng tuyến tính rồi giảm theo cosine.

    Giai đoạn làm nóng cần thiết vì đầu dự đoán khởi tạo ngẫu nhiên còn backbone thì
    pretrained; vào ngay tốc độ học đầy đủ sẽ phá hỏng đặc trưng đã học được.

    Cosine giảm êm, không có bậc nhảy như step decay, và kết thúc ở `final_ratio` chứ
    không về 0 để những epoch cuối vẫn tinh chỉnh được.

    Returns:
        Hệ số nhân vào learning rate gốc của từng nhóm tham số.
    """
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return final_ratio + 0.5 * (1.0 - final_ratio) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model, lr, weight_decay, backbone_mult=0.1, fpn_mult=0.5):
    """AdamW với tốc độ học phân tầng và weight decay có chọn lọc.

    Hai quyết định trong đây:

    - **Tốc độ học phân tầng.** Backbone đã học đặc trưng tốt từ ImageNet nên chỉ cần
      chỉnh nhẹ; đầu dự đoán khởi tạo từ đầu nên cần tốc độ đầy đủ. Dùng chung một
      tốc độ sẽ hoặc phá backbone, hoặc bỏ đói đầu dự đoán.

    - **Không phạt weight decay lên tham số một chiều.** Bias và trọng số chuẩn hoá
      không gây quá khớp; ép chúng về 0 chỉ làm lệch thống kê của lớp chuẩn hoá.
    """
    groups = []
    for module, mult in [(model.backbone, backbone_mult), (model.fpn, fpn_mult),
                         (model.head, 1.0), (model.scales, 1.0)]:
        decay, no_decay = [], []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            (no_decay if param.ndim <= 1 or name.endswith('.bias') or 'scale' in name
             else decay).append(param)
        # 'initial_lr' giữ giá trị gốc để vòng lặp nhân hệ số lịch học vào mỗi bước
        # mà không bị trôi dần.
        if decay:
            groups.append({'params': decay, 'lr': lr * mult, 'initial_lr': lr * mult,
                           'weight_decay': weight_decay})
        if no_decay:
            groups.append({'params': no_decay, 'lr': lr * mult, 'initial_lr': lr * mult,
                           'weight_decay': 0.0})
    return optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def parse_args():
    """Tham số dòng lệnh. Mặc định là cấu hình đã cho kết quả tốt nhất."""
    p = argparse.ArgumentParser(description="Train the indoor-5 object detector")
    p.add_argument('--train_data', type=str, default='./public/annotations/train.json')
    p.add_argument('--val_data', type=str, default='./public/annotations/val.json')
    p.add_argument('--image_dir', type=str, default='./public/train/images')
    p.add_argument('--val_image_dir', type=str, default='./public/val/images')
    p.add_argument('--checkpoint_dir', type=str, default='./models/')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3, help='LR of the detection head')
    p.add_argument('--weight_decay', type=float, default=0.05)
    p.add_argument('--backbone_lr_mult', type=float, default=0.3)
    p.add_argument('--warmup_epochs', type=float, default=3.0)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--img_size', type=int, default=640)
    p.add_argument('--levels', type=str, default='p3', choices=sorted(LEVEL_PRESETS), help='p3 = P3-P5 (strides 8/16/32); p2 also predicts on stride 4')
    p.add_argument('--resize_mode', type=str, default='letterbox', choices=['letterbox', 'square'])
    p.add_argument('--no_multi_scale', action='store_true', help='Stop jittering the input size by +/-25%% every iteration')
    p.add_argument('--topk', type=int, default=10, help='Task-aligned assigner top-k')
    p.add_argument('--tal_alpha', type=float, default=0.5)
    p.add_argument('--tal_beta', type=float, default=6.0)
    p.add_argument('--box_weight', type=float, default=7.5)
    p.add_argument('--cls_weight', type=float, default=1.0)
    p.add_argument('--cls_loss', type=str, default='vfl', choices=['vfl', 'bce'])
    p.add_argument('--conf_thresh', type=float, default=0.01)
    p.add_argument('--nms_thresh', type=float, default=0.5)
    p.add_argument('--val_start_epoch', type=int, default=1)
    p.add_argument('--val_interval', type=int, default=1)
    p.add_argument('--mosaic_prob', type=float, default=0.5, help='Fraction of samples built as a 4-image mosaic')
    p.add_argument('--close_mosaic_epochs', type=int, default=20)
    p.add_argument('--no_mosaic', action='store_true')
    p.add_argument('--cutout_prob', type=float, default=0.0, help='Bbox-aware random erasing. Off by default')
    p.add_argument('--baseline_curve', type=str, default='', help='CSV of epoch,train_loss,val_map to compare against')
    p.add_argument('--guard_margin', type=float, default=0.05, help='Abort once best mAP is this far below the baseline at the same epoch. 0 disables')
    p.add_argument('--guard_strikes', type=int, default=2, help='Consecutive validations below the margin before aborting')
    p.add_argument('--guard_min_epoch', type=int, default=12, help='Never abort before this epoch: a warm start can trail early')
    p.add_argument('--patience', type=int, default=0, help='Stop after N validations with no new best. 0 disables')
    p.add_argument('--allow_overwrite', action='store_true', help='Permit writing over an existing best.pth in --checkpoint_dir')
    p.add_argument('--no_preflight', action='store_true', help='Skip the label-statistics dump before the first epoch')
    p.add_argument('--cache_ram', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--finetune', type=str, default='', help='Warm-start from a checkpoint, then run the full schedule')
    p.add_argument('--keep_cls_head', action='store_true', help='Keep the classifier weights when fine-tuning')
    p.add_argument('--backbone', type=str, default='resnet50', choices=sorted(RESNET_SPECS), help='ImageNet stem used as the feature extractor')
    p.add_argument('--num_convs', type=int, default=2, help='Conv blocks per head branch')
    p.add_argument('--no_channels_last', action='store_true', help='Disable NHWC (on by default on CUDA; NHWC is faster for 3x3 convs under AMP on Ampere/Ada)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--nms_impl', type=str, default='torchvision', choices=['greedy', 'torchvision'], help='Validation only; predict.py always uses the from-scratch NMS')
    return p.parse_args()


def set_seed(seed):
    """Cố định mọi nguồn ngẫu nhiên để hai lượt chạy so sánh được với nhau."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_baseline(path):
    """Đọc history.csv của một lượt trước thành đường cong mAP TỐT NHẤT theo epoch.

    Lấy giá trị tốt nhất tích luỹ chứ không phải mAP từng epoch, để so sánh công
    bằng: cả hai lượt đều được đánh giá bằng thứ tốt nhất chúng đạt tới thời điểm đó.

    Returns:
        dict {epoch: best_map_tới_epoch_đó}; rỗng nếu không có file.
    """
    if not path or not os.path.exists(path):
        return {}
    curve, best = {}, 0.0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            # Bỏ dòng tiêu đề và dòng hỏng.
            if len(parts) < 3 or not parts[0].isdigit():
                continue
            best = max(best, float(parts[2]))
            curve[int(parts[0])] = best
    return curve


def baseline_at(curve, epoch):
    """Giá trị đường cơ sở tại `epoch`, lùi về mốc gần nhất nếu epoch đó không có.

    Cần thiết vì hai lượt có thể đánh giá ở tần suất khác nhau.
    """
    seen = [e for e in curve if e <= epoch]
    return curve[max(seen)] if seen else None


def preflight(dataset, args, n=200):
    """In thống kê nhãn trước khi huấn luyện, để bắt lỗi công thức tăng cường sớm.

    So hai cấu hình trên cùng bộ mẫu: dữ liệu như lúc kiểm tra (không mosaic) và dữ
    liệu như lượt này sẽ thấy. Cảnh báo quan trọng nhất là **tỉ lệ ảnh trống**:
    mosaic ghép bốn ảnh nên gần như luôn có vật, làm biến mất phần lớn ảnh không có
    vật nào — mà chính những ảnh đó dạy mô hình không báo động giả trên nền.
    """
    import copy as _copy
    # Bản sao nông, và tắt cache để không nhân đôi vài trăm MB trong RAM.
    probe = _copy.copy(dataset)
    probe.cache_in_ram = False
    rows = []
    for mosaic_prob, label in [(0.0, 'test-time (no mosaic)'),
                               (dataset.mosaic_prob, 'this run')]:
        probe.mosaic_prob = mosaic_prob
        probe.use_mosaic = mosaic_prob > 0.0
        probe.cutout_prob = dataset.cutout_prob if mosaic_prob else 0.0
        # Cùng seed cho cả hai cấu hình để so trên đúng bộ ảnh.
        rng = random.Random(args.seed)
        idx = rng.sample(range(len(probe)), min(n, len(probe)))
        counts, sides = [], []
        for i in idx:
            b = probe[i][1]['boxes'].numpy()
            counts.append(len(b))
            if len(b):
                # Căn bậc hai của diện tích: một con số thay cho cả rộng lẫn cao.
                sides.extend(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).tolist())
        sides = np.asarray(sides) if sides else np.zeros(1)
        rows.append((label, float(np.mean(counts)),
                     100.0 * sum(c == 0 for c in counts) / len(counts),
                     float(np.median(sides)), 100.0 * float((sides < 32).mean())))
    print(f"\nPreflight on {n} samples (mosaic_prob={dataset.mosaic_prob}, "
          f"cutout_prob={dataset.cutout_prob}):")
    print(f"  {'':<24}{'labels/img':>12}{'empty imgs':>12}{'median box':>12}{'<32px':>9}")
    for label, mean_c, empty, med, small in rows:
        print(f"  {label:<24}{mean_c:>12.2f}{empty:>11.1f}%{med:>11.1f}px{small:>8.1f}%")
    drift = rows[0][2] - rows[1][2]
    if drift > 15.0:
        print(f"  WARNING: this recipe removes {drift:.0f} points of empty-image share. "
              f"Those are the negatives that suppress background false positives.")
    print()


def evaluate(model, loader, device, args, strides):
    """Chạy tập kiểm định và chấm bằng chính bộ chấm của đề.

    Cố ý gọi public/tools/evaluate_predictions.py qua subprocess thay vì tự cài mAP:
    con số trong log khi đó là con số bộ chấm sẽ cho, không phải xấp xỉ của mình.
    Chi phí khoảng 1,1 giây mỗi lần, tức ~0,5% tổng thời gian huấn luyện.

    Returns:
        mAP@0.5 dạng float; 0.0 nếu không chấm được (không làm hỏng lượt chạy).
    """
    model.eval()
    nhwc = device.type == 'cuda' and not args.no_channels_last
    predictions = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="  [val]", leave=False):
            images = images.to(device, non_blocking=True)
            if nhwc:
                images = images.contiguous(memory_format=torch.channels_last)
            # Truyền metas để hộp về đúng toạ độ ảnh gốc — giống hệt đường suy luận
            # thật, nên số đo ở đây so sánh được với điểm chấm cuối.
            results = post_process(
                model(images), strides, args.img_size,
                [t['orig_size'] for t in targets], metas=[t['meta'] for t in targets],
                conf_thresh=args.conf_thresh, nms_thresh=args.nms_thresh,
                impl=args.nms_impl)
            for result, target in zip(results, targets):
                orig_h, orig_w = target['orig_size']
                entry = {'image_id': target['image_id'], 'boxes': []}
                for j in range(len(result['boxes'])):
                    b = result['boxes'][j].tolist()
                    x1 = max(0.0, min(b[0], orig_w - 1.0))
                    y1 = max(0.0, min(b[1], orig_h - 1.0))
                    x2 = max(x1 + 1.0, min(b[2], float(orig_w)))
                    y2 = max(y1 + 1.0, min(b[3], float(orig_h)))
                    entry['boxes'].append({
                        'class': CLASSES[int(result['labels'][j])],
                        'confidence': round(min(max(float(result['scores'][j]), 0.0), 1.0), 5),
                        'bbox': [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                    })
                predictions.append(entry)
    tool = os.path.join(REPO_ROOT, 'public', 'tools', 'evaluate_predictions.py')
    if not os.path.exists(tool):
        print(f"  [val] evaluator not found at {tool}; skipping mAP.")
        return 0.0
    fd, pred_path = tempfile.mkstemp(suffix='.json')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(predictions, f)
        proc = subprocess.run(
            [sys.executable, tool, '--ground_truth', args.val_data,
             '--predictions', pred_path, '--allow_missing_images'],
            capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  [val] evaluator failed: {proc.stderr.strip()[:500]}")
            return 0.0
        score = json.loads(proc.stdout)
        # In AP từng lớp: mAP trung bình có thể che một lớp đang sụp hẳn.
        per_class = score.get('per_class', {})
        detail = " | ".join(f"{c}:{per_class[c]['ap'] * 100:.1f}" for c in CLASSES if c in per_class)
        print(f"  [val] mAP@0.5 = {score['mAP@0.5'] * 100:.2f}%  ({detail})")
        return float(score.get('mAP@0.5', 0.0))
    except Exception as exc:
        # Lỗi khi chấm không được phép giết lượt huấn luyện đang chạy.
        print(f"  [val] evaluation error: {exc}")
        return 0.0
    finally:
        try:
            os.unlink(pred_path)
        except OSError:
            pass


def main():
    """Dựng mọi thứ rồi chạy vòng huấn luyện."""
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_path = os.path.join(args.checkpoint_dir, 'best.pth')
    # Bảo vệ kết quả cũ: đổi tên thay vì ghi đè. Đề yêu cầu lệnh huấn luyện phải chạy
    # được ngay cả khi best.pth đã tồn tại, mà cách an toàn duy nhất là không xoá gì.
    if os.path.exists(best_path) and not args.allow_overwrite and not args.resume:
        try:
            existing = torch.load(best_path, map_location='cpu', weights_only=True)
            held = float(existing.get('map50', 0.0))
        except Exception:
            held = 0.0
        stamp = time.strftime('%Y%m%d-%H%M%S')
        kept = os.path.join(args.checkpoint_dir, f'best.prev-{stamp}.pth')
        os.replace(best_path, kept)
        print(f"[checkpoint] {best_path} (mAP@0.5 = {held:.4f}) already existed; "
              f"moved to {kept} so this run cannot destroy it.", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == 'cuda'
    if use_cuda:
        # cudnn.benchmark dò thuật toán tích chập nhanh nhất cho từng kích thước. Với
        # multi-scale có 11 kích thước khác nhau, việc dò này làm epoch 1 chậm khoảng
        # 4,6 lần — chi phí một lần, các epoch sau hưởng lợi.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    levels = LEVEL_PRESETS[args.levels]
    mosaic_prob = 0.0 if args.no_mosaic else args.mosaic_prob
    train_set = DetectionDataset(args.train_data, args.image_dir, img_size=args.img_size,
                                 is_train=True, cache_in_ram=args.cache_ram,
                                 mosaic_prob=mosaic_prob, resize_mode=args.resize_mode,
                                 cutout_prob=args.cutout_prob)
    val_set = DetectionDataset(args.val_data, args.val_image_dir, img_size=args.img_size,
                               is_train=False, cache_in_ram=args.cache_ram,
                               resize_mode=args.resize_mode)
    loader_kw = dict(num_workers=args.num_workers, collate_fn=collate_fn,
                     pin_memory=use_cuda,
                     # persistent_workers: không dựng lại tiến trình con mỗi epoch,
                     # tiết kiệm vài giây và giữ nguyên cache trong từng worker.
                     persistent_workers=args.num_workers > 0)
    # drop_last chỉ ở tập train: batch cuối thiếu cỡ làm thống kê chuẩn hoá nhiễu.
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **loader_kw)
    model = SimpleDetector(num_classes=len(CLASSES), pretrained_backbone=True,
                           levels=levels, num_convs=args.num_convs,
                           backbone=args.backbone).to(device)
    # NHWC: tensor core của Ampere/Ada chạy conv 3x3 dưới AMP nhanh hơn ở bố cục này.
    nhwc = use_cuda and not args.no_channels_last
    if nhwc:
        model = model.to(memory_format=torch.channels_last)
    criterion = DetectionLoss(num_classes=len(CLASSES), strides=model.strides,
                              topk=args.topk, alpha=args.tal_alpha, beta=args.tal_beta,
                              box_weight=args.box_weight, cls_weight=args.cls_weight,
                              cls_loss=args.cls_loss)
    optimizer = build_optimizer(model, args.lr, args.weight_decay,
                                backbone_mult=args.backbone_lr_mult)
    start_epoch, best_map = 0, 0.0
    ema = None
    if args.finetune:
        if not os.path.exists(args.finetune):
            raise SystemExit(f"--finetune: {args.finetune} does not exist")
        best_path = os.path.join(args.checkpoint_dir, 'best.pth')
        # Chặn cái bẫy tự huỷ: khởi động ấm từ chính file mà lượt này sắp ghi đè.
        if os.path.exists(best_path) and os.path.samefile(args.finetune, best_path):
            spare = os.path.join(args.checkpoint_dir, 'pretrain.pth')
            raise SystemExit(
                f"--finetune points at {best_path}, which this run overwrites as soon as it "
                f"beats mAP 0.\nCopy it first:  cp {best_path} {spare}\n"
                f"then pass:      --finetune {spare}")
        ckpt = torch.load(args.finetune, map_location='cpu', weights_only=True)
        weights = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict') or ckpt
        state = model.state_dict()
        src_levels = infer_arch_from_state_dict(weights)[0]
        # Đổi cấu hình tầng giữa hai lượt thì hệ số Scale phải được ánh xạ theo TẦNG
        # chứ không theo vị trí trong danh sách, nếu không scale của P3 sẽ nhảy sang P4.
        if tuple(src_levels) != tuple(levels):
            by_level = {lv: weights[f'scales.{j}.scale']
                        for j, lv in enumerate(src_levels)
                        if f'scales.{j}.scale' in weights}
            weights = {k: v for k, v in weights.items() if not k.startswith('scales.')}
            for i, lv in enumerate(levels):
                if lv in by_level:
                    weights[f'scales.{i}.scale'] = by_level[lv]
            print(f"Warm-start: remapped level scales {tuple(src_levels)} -> {tuple(levels)}")
        # Mặc định khởi tạo lại đầu phân lớp: giữ nó lại sẽ mang theo cả thiên lệch
        # của lượt cũ, làm lượt mới khó thoát khỏi cực trị địa phương đó.
        skip = () if args.keep_cls_head else ('head.cls_head.',)
        # Chỉ nhận tensor trùng cả tên lẫn shape, nên đổi backbone vẫn nạp được phần dùng chung.
        matched = {k: v for k, v in weights.items()
                   if k in state and v.shape == state[k].shape
                   and not k.startswith(skip)}
        state.update(matched)
        model.load_state_dict(state)
        pct = 100.0 * sum(v.numel() for v in matched.values()) / sum(v.numel() for v in state.values())
        print(f"Warm-start from {args.finetune}: {len(matched)}/{len(state)} tensors "
              f"({pct:.1f}% of parameters)"
              + ("" if args.keep_cls_head else "; cls_head re-initialised to the 0.01 prior."))
    elif args.resume:
        last = os.path.join(args.checkpoint_dir, 'last.pth')
        if os.path.exists(last):
            # weights_only=False vì last.pth còn chứa trạng thái optimizer, không phải
            # toàn tensor. Chỉ an toàn với file do chính mình ghi ra.
            ckpt = torch.load(last, map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            if ckpt.get('optimizer_state_dict'):
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            start_epoch = int(ckpt.get('epoch', -1)) + 1
            best_map = float(ckpt.get('best_map', 0.0))
            if ckpt.get('ema_state_dict'):
                ema = ModelEMA(model)
                ema.ema.load_state_dict(ckpt['ema_state_dict'])
            print(f"Resumed at epoch {start_epoch + 1}/{args.epochs} (best mAP {best_map:.4f}).")
        else:
            print(f"--resume requested but {last} does not exist; starting fresh.")
    if ema is None:
        ema = ModelEMA(model)
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    global_step = start_epoch * steps_per_epoch
    # Khớp bộ đếm EMA khi chạy tiếp, để hệ số làm nóng không bị đặt lại về đầu.
    ema.updates = global_step
    scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)
    # Kích thước multi-scale phải chia hết cho stride lớn nhất, nếu không tầng sâu
    # nhất cho lưới lẻ.
    grid = max(model.strides)
    if not args.no_preflight and start_epoch == 0:
        preflight(train_set, args)
    # Lưu lại toàn bộ tham số của lượt chạy: không có file này thì vài tuần sau không
    # ai dựng lại được kết quả.
    with open(os.path.join(args.checkpoint_dir, 'args.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    history_path = os.path.join(args.checkpoint_dir, 'history.csv')
    if start_epoch == 0 or not os.path.exists(history_path):
        with open(history_path, 'w', encoding='utf-8') as f:
            f.write('epoch,train_loss,val_map,best_map,baseline_best,delta\n')
    # Bắt cấu hình mâu thuẫn: mosaic tắt suốt lượt trong khi log vẫn khoe mosaic_prob.
    if not args.no_mosaic and args.close_mosaic_epochs >= args.epochs:
        raise SystemExit(
            f"--close_mosaic_epochs {args.close_mosaic_epochs} >= --epochs {args.epochs}: "
            f"mosaic would be off for the entire run while the log still claims "
            f"mosaic_prob {mosaic_prob}.\nUse --no_mosaic if that is the intent, or lower "
            f"--close_mosaic_epochs.")
    baseline = load_baseline(args.baseline_curve)
    if baseline:
        span = max(baseline)
        print(f"Guard: comparing against {args.baseline_curve} "
              f"({len(baseline)} validations over {span} epochs, "
              f"best {max(baseline.values()):.4f}); abort at {args.guard_strikes} "
              f"consecutive validations more than {args.guard_margin:.3f} below it, "
              f"from epoch {args.guard_min_epoch}.")
        if args.epochs > 1.5 * span:
            print(f"  NOTE: this run is {args.epochs} epochs against a {span}-epoch "
                  f"baseline. Per-epoch progress is not comparable; raise "
                  f"--guard_margin or --guard_min_epoch, or the guard may fire early.")
    elif args.guard_margin > 0:
        print(f"Guard: {args.baseline_curve} not found - running unguarded.")
    strikes, stale = 0, 0
    for epoch in range(start_epoch, args.epochs):
        # Tắt mosaic ở những epoch cuối: ảnh ghép giúp học nhanh nhưng khác phân phối
        # ảnh thật, nên phải cho mô hình quen lại với ảnh nguyên vẹn trước khi kết thúc.
        if not args.no_mosaic and epoch >= args.epochs - args.close_mosaic_epochs:
            if train_set.use_mosaic:
                print(f"Epoch {epoch + 1}: mosaic disabled for the remaining epochs.")
            train_set.set_mosaic(False)
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images, targets in pbar:
            # Cập nhật learning rate theo TỪNG BƯỚC, không theo epoch: lịch cosine
            # mượt hơn hẳn và giai đoạn làm nóng cần độ phân giải này.
            mult = lr_multiplier(global_step, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * mult
            images = images.to(device, non_blocking=True)
            boxes = [t['boxes'].to(device, non_blocking=True) for t in targets]
            labels = [t['labels'].to(device, non_blocking=True) for t in targets]
            if not args.no_multi_scale:
                # Đổi kích thước ảnh vào mỗi iteration trong khoảng +/-25%, giúp mô
                # hình bền với thay đổi tỉ lệ — chính là thứ TTA đa tỉ lệ khai thác
                # lúc suy luận. Trung bình 11 kích thước chỉ đắt hơn 640 cố định ~2,5%.
                lo = int(args.img_size * 0.75 // grid) * grid
                hi = int(args.img_size * 1.25 // grid) * grid
                size = random.randrange(lo, hi + grid, grid)
                if size != images.shape[-1]:
                    ratio = size / images.shape[-1]
                    images = F.interpolate(images, size=(size, size), mode='bilinear',
                                           align_corners=False)
                    # Hộp phải co theo đúng hệ số, nếu không nhãn lệch khỏi ảnh.
                    boxes = [b * ratio for b in boxes]
            if nhwc:
                images = images.contiguous(memory_format=torch.channels_last)
            batch_targets = [{'boxes': b, 'labels': l} for b, l in zip(boxes, labels)]
            with torch.amp.autocast('cuda', enabled=use_cuda):
                loss, parts = criterion(model(images), batch_targets)
            # Một batch hỏng không được phép giết cả lượt chạy ba tiếng.
            if not torch.isfinite(loss):
                print("  non-finite loss, skipping batch")
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            # PHẢI unscale trước khi cắt gradient: nếu không, ngưỡng 10.0 sẽ được so
            # với gradient đã nhân hệ số scale và phép cắt trở nên vô nghĩa.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            global_step += 1
            running += parts['loss_total']
            # 'pos' là số ô dương; nó tụt về 0 là dấu hiệu assigner đang hỏng.
            pbar.set_postfix({'box': f"{parts['loss_box']:.3f}",
                              'cls': f"{parts['loss_cls']:.3f}",
                              'pos': parts['num_pos'],
                              'lr': f"{optimizer.param_groups[-1]['lr']:.2e}"})
        train_loss = running / steps_per_epoch
        do_val = (epoch + 1 >= args.val_start_epoch and
                  ((epoch + 1) % args.val_interval == 0 or epoch + 1 == args.epochs))
        # Đánh giá bản EMA, không phải bản thô — đó cũng là bản sẽ được lưu và đem chấm.
        current_map = evaluate(ema.ema, val_loader, device, args, model.strides) if do_val else 0.0
        if current_map > best_map:
            best_map = current_map
            is_best = True
        else:
            is_best = False
        ref = baseline_at(baseline, epoch + 1) if do_val else None
        delta = (best_map - ref) if ref is not None else None
        suffix = (f"  baseline={ref:.4f}  delta={delta:+.4f}" if delta is not None else "")
        print(f"Epoch {epoch + 1}/{args.epochs}  train_loss={train_loss:.4f}  "
              f"val_mAP={current_map:.4f}  best={best_map:.4f}{suffix}")
        if do_val:
            ref_col = '' if ref is None else '%.4f' % ref
            delta_col = '' if delta is None else '%+.4f' % delta
            with open(history_path, 'a', encoding='utf-8') as f:
                f.write('%d,%.4f,%.4f,%.4f,%s,%s\n'
                        % (epoch + 1, train_loss, current_map, best_map, ref_col, delta_col))
        if is_best:
            # best.pth chỉ chứa trọng số EMA và siêu dữ liệu cần cho suy luận — nhỏ gọn
            # và đủ để predict.py dựng lại đúng kiến trúc.
            torch.save({'model_state_dict': ema.ema.state_dict(),
                        'levels': list(levels), 'img_size': args.img_size, 'backbone': args.backbone,
                        'resize_mode': args.resize_mode, 'classes': CLASSES,
                        'map50': best_map},
                       os.path.join(args.checkpoint_dir, 'best.pth'))
            print(f"  saved new best.pth (mAP@0.5 = {best_map * 100:.2f}%)")
        # last.pth ghi MỖI epoch và chứa cả trạng thái optimizer, để --resume tiếp
        # được đúng chỗ nếu máy thuê bị ngắt giữa chừng.
        torch.save({'model_state_dict': model.state_dict(),
                    'ema_state_dict': ema.ema.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch, 'best_map': best_map,
                    'levels': list(levels), 'img_size': args.img_size, 'backbone': args.backbone,
                    'resize_mode': args.resize_mode},
                   os.path.join(args.checkpoint_dir, 'last.pth'))
        if not do_val:
            continue
        stale = 0 if is_best else stale + 1
        if args.patience and stale >= args.patience:
            print(f"\nSTOP: {stale} validations without a new best (--patience "
                  f"{args.patience}). Best mAP@0.5 = {best_map:.4f} at epoch "
                  f"{epoch + 1 - stale * args.val_interval}.")
            break
        # Chốt chặn chi phí: huỷ lượt chạy đang thua đường cơ sở. Đòi nhiều lần liên
        # tiếp và một epoch tối thiểu, vì khởi động ấm có thể trễ ở giai đoạn đầu.
        if args.guard_margin > 0 and delta is not None and epoch + 1 >= args.guard_min_epoch:
            strikes = strikes + 1 if delta < -args.guard_margin else 0
            if strikes >= args.guard_strikes:
                print(f"\nABORT at epoch {epoch + 1}: best mAP {best_map:.4f} is "
                      f"{-delta:.4f} below the baseline's {ref:.4f} for "
                      f"{strikes} consecutive validations.")
                print(f"The 100-epoch resnet50 run hit this at epoch 22 and ran 78 more "
                      f"epochs anyway. Nothing after this point recovered it.")
                print(f"Curve so far: {history_path}")
                raise SystemExit(3)
    print(f"Training finished. Best val mAP@0.5 = {best_map * 100:.2f}%")


if __name__ == '__main__':
    main()
