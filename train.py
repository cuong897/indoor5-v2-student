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
LEVEL_PRESETS = {'p2': (0, 1, 2, 3), 'p3': (1, 2, 3)}


class ModelEMA:

    def __init__(self, model, decay=0.9998, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        self.updates = 0
        self.decay_fn = lambda x: decay * (1.0 - math.exp(-x / tau))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay_fn(self.updates)
        for ema_p, model_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(d).add_(model_p.detach(), alpha=1.0 - d)
        for v_e, v_m in zip(self.ema.buffers(), model.buffers()):
            v_e.copy_(v_m)


def lr_multiplier(step, total_steps, warmup_steps, final_ratio=0.01):
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return final_ratio + 0.5 * (1.0 - final_ratio) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model, lr, weight_decay, backbone_mult=0.1, fpn_mult=0.5):
    groups = []
    for module, mult in [(model.backbone, backbone_mult), (model.fpn, fpn_mult),
                         (model.head, 1.0), (model.scales, 1.0)]:
        decay, no_decay = [], []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            (no_decay if param.ndim <= 1 or name.endswith('.bias') or 'scale' in name
             else decay).append(param)
        if decay:
            groups.append({'params': decay, 'lr': lr * mult, 'initial_lr': lr * mult,
                           'weight_decay': weight_decay})
        if no_decay:
            groups.append({'params': no_decay, 'lr': lr * mult, 'initial_lr': lr * mult,
                           'weight_decay': 0.0})
    return optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def parse_args():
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_baseline(path):
    if not path or not os.path.exists(path):
        return {}
    curve, best = {}, 0.0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3 or not parts[0].isdigit():
                continue
            best = max(best, float(parts[2]))
            curve[int(parts[0])] = best
    return curve


def baseline_at(curve, epoch):
    seen = [e for e in curve if e <= epoch]
    return curve[max(seen)] if seen else None


def preflight(dataset, args, n=200):
    import copy as _copy
    probe = _copy.copy(dataset)
    probe.cache_in_ram = False
    rows = []
    for mosaic_prob, label in [(0.0, 'test-time (no mosaic)'),
                               (dataset.mosaic_prob, 'this run')]:
        probe.mosaic_prob = mosaic_prob
        probe.use_mosaic = mosaic_prob > 0.0
        probe.cutout_prob = dataset.cutout_prob if mosaic_prob else 0.0
        rng = random.Random(args.seed)
        idx = rng.sample(range(len(probe)), min(n, len(probe)))
        counts, sides = [], []
        for i in idx:
            b = probe[i][1]['boxes'].numpy()
            counts.append(len(b))
            if len(b):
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
    model.eval()
    nhwc = device.type == 'cuda' and not args.no_channels_last
    predictions = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="  [val]", leave=False):
            images = images.to(device, non_blocking=True)
            if nhwc:
                images = images.contiguous(memory_format=torch.channels_last)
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
        per_class = score.get('per_class', {})
        detail = " | ".join(f"{c}:{per_class[c]['ap'] * 100:.1f}" for c in CLASSES if c in per_class)
        print(f"  [val] mAP@0.5 = {score['mAP@0.5'] * 100:.2f}%  ({detail})")
        return float(score.get('mAP@0.5', 0.0))
    except Exception as exc:
        print(f"  [val] evaluation error: {exc}")
        return 0.0
    finally:
        try:
            os.unlink(pred_path)
        except OSError:
            pass


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_path = os.path.join(args.checkpoint_dir, 'best.pth')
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
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **loader_kw)
    model = SimpleDetector(num_classes=len(CLASSES), pretrained_backbone=True,
                           levels=levels, num_convs=args.num_convs,
                           backbone=args.backbone).to(device)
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
        if tuple(src_levels) != tuple(levels):
            by_level = {lv: weights[f'scales.{j}.scale']
                        for j, lv in enumerate(src_levels)
                        if f'scales.{j}.scale' in weights}
            weights = {k: v for k, v in weights.items() if not k.startswith('scales.')}
            for i, lv in enumerate(levels):
                if lv in by_level:
                    weights[f'scales.{i}.scale'] = by_level[lv]
            print(f"Warm-start: remapped level scales {tuple(src_levels)} -> {tuple(levels)}")
        skip = () if args.keep_cls_head else ('head.cls_head.',)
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
    ema.updates = global_step
    scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)
    grid = max(model.strides)
    if not args.no_preflight and start_epoch == 0:
        preflight(train_set, args)
    with open(os.path.join(args.checkpoint_dir, 'args.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    history_path = os.path.join(args.checkpoint_dir, 'history.csv')
    if start_epoch == 0 or not os.path.exists(history_path):
        with open(history_path, 'w', encoding='utf-8') as f:
            f.write('epoch,train_loss,val_map,best_map,baseline_best,delta\n')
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
        if not args.no_mosaic and epoch >= args.epochs - args.close_mosaic_epochs:
            if train_set.use_mosaic:
                print(f"Epoch {epoch + 1}: mosaic disabled for the remaining epochs.")
            train_set.set_mosaic(False)
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images, targets in pbar:
            mult = lr_multiplier(global_step, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * mult
            images = images.to(device, non_blocking=True)
            boxes = [t['boxes'].to(device, non_blocking=True) for t in targets]
            labels = [t['labels'].to(device, non_blocking=True) for t in targets]
            if not args.no_multi_scale:
                lo = int(args.img_size * 0.75 // grid) * grid
                hi = int(args.img_size * 1.25 // grid) * grid
                size = random.randrange(lo, hi + grid, grid)
                if size != images.shape[-1]:
                    ratio = size / images.shape[-1]
                    images = F.interpolate(images, size=(size, size), mode='bilinear',
                                           align_corners=False)
                    boxes = [b * ratio for b in boxes]
            if nhwc:
                images = images.contiguous(memory_format=torch.channels_last)
            batch_targets = [{'boxes': b, 'labels': l} for b, l in zip(boxes, labels)]
            with torch.amp.autocast('cuda', enabled=use_cuda):
                loss, parts = criterion(model(images), batch_targets)
            if not torch.isfinite(loss):
                print("  non-finite loss, skipping batch")
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            global_step += 1
            running += parts['loss_total']
            pbar.set_postfix({'box': f"{parts['loss_box']:.3f}",
                              'cls': f"{parts['loss_cls']:.3f}",
                              'pos': parts['num_pos'],
                              'lr': f"{optimizer.param_groups[-1]['lr']:.2e}"})
        train_loss = running / steps_per_epoch
        do_val = (epoch + 1 >= args.val_start_epoch and
                  ((epoch + 1) % args.val_interval == 0 or epoch + 1 == args.epochs))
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
            torch.save({'model_state_dict': ema.ema.state_dict(),
                        'levels': list(levels), 'img_size': args.img_size, 'backbone': args.backbone,
                        'resize_mode': args.resize_mode, 'classes': CLASSES,
                        'map50': best_map},
                       os.path.join(args.checkpoint_dir, 'best.pth'))
            print(f"  saved new best.pth (mAP@0.5 = {best_map * 100:.2f}%)")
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
