"""Đầu dự đoán và mô hình hoàn chỉnh.

Mô hình anchor-free kiểu FCOS/YOLO: mỗi ô lưới dự đoán bốn khoảng cách từ tâm nó
ra bốn cạnh của hộp, cộng với điểm cho từng lớp. Không có hộp neo, không có nhánh
objectness (mặc định) — điểm lớp tự đóng luôn vai trò độ tin cậy.

Hai hàm `infer_*_from_state_dict` ở cuối cho phép predict.py dựng lại đúng kiến
trúc chỉ từ file trọng số, nên người chấm không phải truyền thêm tham số nào.
"""
import math
import torch
import torch.nn as nn

from utils.backbone import ResNetBackbone, PANet
from utils.misc import NUM_CLASSES, ALL_STRIDES


class Scale(nn.Module):
    """Một hệ số nhân học được, riêng cho mỗi tầng đặc trưng.

    Đầu dự đoán dùng chung trọng số cho cả ba tầng, nhưng hộp ở tầng stride 8 và
    tầng stride 32 có kích thước khác nhau hàng chục lần. Hệ số này cho mỗi tầng tự
    chỉnh thang đo của mình mà không cần ba đầu riêng biệt.
    """

    def __init__(self, init_val=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


class DetectionHead(nn.Module):
    """Đầu dự đoán decoupled: hai nhánh riêng cho phân lớp và hồi quy hộp.

    Tách nhánh vì hai nhiệm vụ cần đặc trưng khác nhau — nhận ra "đây là cái ghế"
    dựa vào ngữ nghĩa, còn định vị cạnh ghế dựa vào biên ảnh. Dùng chung một nhánh
    thì hai mục tiêu kéo nhau.

    Args:
        num_convs: số khối conv trong mỗi nhánh trước lớp dự đoán cuối.
        use_obj: có thêm nhánh objectness hay không. Mặc định tắt.
    """

    def __init__(self, in_channels=256, num_classes=NUM_CLASSES, num_convs=2, use_obj=False):
        super().__init__()
        self.use_obj = use_obj
        def branch():
            layers = []
            for _ in range(num_convs):
                layers += [
                    nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                    # GroupNorm chứ không BatchNorm: đầu này dùng chung cho ba tầng
                    # có thống kê rất khác nhau, mà BatchNorm lại gộp thống kê theo
                    # batch nên sẽ trộn lẫn ba phân phối. GroupNorm chuẩn hoá trong
                    # từng mẫu nên miễn nhiễm với chuyện đó.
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
        """Khởi tạo, trong đó bias của nhánh phân lớp được đặt lệch có chủ đích."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        # Đặt bias sao cho sigmoid(bias) = 0.01, tức lúc mới khởi tạo mô hình đoán
        # "hầu như không có vật ở đây". Đúng với thực tế: trong 8400 ô thì chỉ vài
        # chục ô là positive. Không có mẹo này, loss của hàng nghìn ô âm sẽ áp đảo
        # và mô hình mất nhiều epoch đầu chỉ để học cách nói "không".
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for head in [self.cls_head] + ([self.obj_head] if self.obj_head is not None else []):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.constant_(head.bias, bias_value)
        nn.init.normal_(self.bbox_head.weight, std=0.01)
        nn.init.constant_(self.bbox_head.bias, 0.0)

    def forward(self, x, scale_module=None):
        """Trả về tensor [B, H, W, C] với C = 4 + (1 nếu có obj) + num_classes.

        Thứ tự kênh là (l, t, r, b), rồi obj nếu có, rồi điểm từng lớp — đúng thứ tự
        mà decode_all_predictions và DetectionLoss mong đợi.
        """
        cls_feat = self.cls_branch(x)
        reg_feat = self.reg_branch(x)
        cls = self.cls_head(cls_feat)
        raw_bbox = self.bbox_head(reg_feat)
        if scale_module is not None:
            raw_bbox = scale_module(raw_bbox)
        # exp để bốn khoảng cách luôn dương — hộp không thể có cạnh âm. clamp trước
        # khi exp chặn tràn số: exp(6) khoảng 403 lần stride, đã thừa cho mọi hộp.
        bbox = torch.exp(raw_bbox.clamp(-6.0, 6.0))
        parts = [bbox]
        if self.obj_head is not None:
            parts.append(self.obj_head(reg_feat))
        parts.append(cls)
        out = torch.cat(parts, dim=1)
        # Đổi từ [B, C, H, W] của conv sang [B, H, W, C] để phần sau đánh chỉ số
        # theo ô lưới cho tự nhiên. contiguous() vì permute chỉ đổi stride, mà
        # reshape sau đó đòi bộ nhớ liền mạch.
        return out.permute(0, 2, 3, 1).contiguous()


class SimpleDetector(nn.Module):
    """Ghép backbone + PANet + head thành mô hình hoàn chỉnh.

    Args:
        levels: chỉ số tầng dùng để dự đoán, tính theo ALL_STRIDES. Mặc định lấy cả
            bốn, nhưng train.py truyền (1, 2, 3) tức P3-P5 — bỏ stride 4 vì tầng đó
            tốn phần lớn chi phí tính toán mà đóng góp rất ít hộp.
        use_obj: bật nhánh objectness. Để tắt vì điểm lớp đã đóng vai trò đó, và
            thêm một nhánh nữa chỉ làm loãng tín hiệu.
    """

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
        # Một head duy nhất dùng chung cho mọi tầng: ít tham số hơn, và buộc mô hình
        # học đặc trưng bất biến theo tỉ lệ thay vì học riêng cho từng kích cỡ.
        self.head = DetectionHead(in_channels=256, num_classes=num_classes,
                                  num_convs=num_convs, use_obj=use_obj)
        self.scales = nn.ModuleList([Scale(init_val=1.0) for _ in self.levels])

    def forward(self, x):
        """Trả về danh sách tensor [B, H, W, C], mỗi phần tử ứng với một tầng trong `levels`."""
        feats = self.fpn(*self.backbone(x))
        return [self.head(feats[lv], self.scales[i]) for i, lv in enumerate(self.levels)]


def infer_backbone_from_state_dict(state_dict):
    """Đoán tên backbone chỉ từ hình dạng của file trọng số.

    ResNet-34 dùng khối BasicBlock (hai conv), ResNet-50 trở lên dùng Bottleneck
    (ba conv) — nên sự có mặt của `conv3` là dấu hiệu phân biệt. Giữa 50 và 101 thì
    phân biệt bằng số khối trong layer3: 6 với ResNet-50, 23 với ResNet-101.
    """
    if 'backbone.layer1.0.conv3.weight' not in state_dict:
        return 'resnet34'
    blocks = {int(k.split('.')[2]) for k in state_dict
              if k.startswith('backbone.layer3.') and len(k.split('.')) > 3}
    return 'resnet101' if (max(blocks) + 1 if blocks else 0) > 12 else 'resnet50'


def infer_arch_from_state_dict(state_dict, num_classes=NUM_CLASSES):
    """Dựng lại toàn bộ cấu hình kiến trúc từ file trọng số.

    Nhờ hàm này mà predict.py chạy được với đúng lệnh bắt buộc của đề, không cần
    ai truyền thêm --levels hay --backbone: mọi thứ suy ra từ chính best.pth.

    Returns:
        (levels, num_convs, use_obj, backbone_name)
    """
    use_obj = any(k.startswith('head.obj_head.') for k in state_dict)
    # Số phần tử trong ModuleList `scales` bằng đúng số tầng dự đoán.
    n_scales = len({k.split('.')[1] for k in state_dict if k.startswith('scales.')})
    if n_scales == 4 or n_scales == 0:
        levels = (0, 1, 2, 3)
    elif n_scales == 3:
        levels = (1, 2, 3)
    else:
        # Quy ước: luôn bỏ từ tầng nông nhất trở đi, nên các tầng còn lại là đuôi dãy.
        levels = tuple(range(4 - n_scales, 4))
    # Mỗi khối trong nhánh gồm ba module (conv, norm, act), nên chỉ số lớn nhất chia
    # cho 3 rồi cộng 1 ra số khối.
    conv_ids = {int(k.split('.')[2]) for k in state_dict if k.startswith('head.cls_branch.')}
    num_convs = (max(conv_ids) // 3 + 1) if conv_ids else 2
    return levels, num_convs, use_obj, infer_backbone_from_state_dict(state_dict)
