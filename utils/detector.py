import math
import torch
import torch.nn as nn

from utils.backbone import ResNetBackbone, PANet
from utils.misc import NUM_CLASSES, ALL_STRIDES


class Scale(nn.Module):

    def __init__(self, init_val=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


class DetectionHead(nn.Module):

    def __init__(self, in_channels=256, num_classes=NUM_CLASSES, num_convs=2, use_obj=False):
        super().__init__()
        self.use_obj = use_obj
        def branch():
            layers = []
            for _ in range(num_convs):
                layers += [
                    nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                    nn.GroupNorm(32, in_channels),
                    nn.SiLU(inplace=True),
                ]
            return nn.Sequential(*layers)
        self.cls_branch = branch()
        self.reg_branch = branch()
        self.cls_head = nn.Conv2d(in_channels, num_classes, 1)
        self.bbox_head = nn.Conv2d(in_channels, 4, 1)
        self.obj_head = nn.Conv2d(in_channels, 1, 1) if use_obj else None
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for head in [self.cls_head] + ([self.obj_head] if self.obj_head is not None else []):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.constant_(head.bias, bias_value)
        nn.init.normal_(self.bbox_head.weight, std=0.01)
        nn.init.constant_(self.bbox_head.bias, 0.0)

    def forward(self, x, scale_module=None):
        cls_feat = self.cls_branch(x)
        reg_feat = self.reg_branch(x)
        cls = self.cls_head(cls_feat)
        raw_bbox = self.bbox_head(reg_feat)
        if scale_module is not None:
            raw_bbox = scale_module(raw_bbox)
        bbox = torch.exp(raw_bbox.clamp(-6.0, 6.0))
        parts = [bbox]
        if self.obj_head is not None:
            parts.append(self.obj_head(reg_feat))
        parts.append(cls)
        out = torch.cat(parts, dim=1)
        return out.permute(0, 2, 3, 1).contiguous()


class SimpleDetector(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES, pretrained_backbone=True,
                 levels=(0, 1, 2, 3), num_convs=2, use_obj=False,
                 backbone='resnet34'):
        super().__init__()
        self.levels = tuple(levels)
        self.strides = [ALL_STRIDES[i] for i in self.levels]
        self.num_classes = num_classes
        self.use_obj = use_obj
        self.backbone = ResNetBackbone(backbone, pretrained=pretrained_backbone)
        self.fpn = PANet(in_channels_list=self.backbone.out_channels, out_channels=256)
        self.head = DetectionHead(in_channels=256, num_classes=num_classes,
                                  num_convs=num_convs, use_obj=use_obj)
        self.scales = nn.ModuleList([Scale(init_val=1.0) for _ in self.levels])

    def forward(self, x):
        feats = self.fpn(*self.backbone(x))
        return [self.head(feats[lv], self.scales[i]) for i, lv in enumerate(self.levels)]


def infer_backbone_from_state_dict(state_dict):
    if 'backbone.layer1.0.conv3.weight' not in state_dict:
        return 'resnet34'
    blocks = {int(k.split('.')[2]) for k in state_dict
              if k.startswith('backbone.layer3.') and len(k.split('.')) > 3}
    return 'resnet101' if (max(blocks) + 1 if blocks else 0) > 12 else 'resnet50'


def infer_arch_from_state_dict(state_dict, num_classes=NUM_CLASSES):
    use_obj = any(k.startswith('head.obj_head.') for k in state_dict)
    n_scales = len({k.split('.')[1] for k in state_dict if k.startswith('scales.')})
    if n_scales == 4 or n_scales == 0:
        levels = (0, 1, 2, 3)
    elif n_scales == 3:
        levels = (1, 2, 3)
    else:
        levels = tuple(range(4 - n_scales, 4))
    conv_ids = {int(k.split('.')[2]) for k in state_dict if k.startswith('head.cls_branch.')}
    num_convs = (max(conv_ids) // 3 + 1) if conv_ids else 2
    return levels, num_convs, use_obj, infer_backbone_from_state_dict(state_dict)
