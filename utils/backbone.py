"""Mạng trích xuất đặc trưng: ResNet của torchvision + PANet tự cài.

Ranh giới thư viện ở đây rất rõ và hay bị hỏi: torchvision CHỈ cung cấp thân
ResNet đã huấn luyện trên ImageNet. Phần trộn đặc trưng đa tầng (PANet) là tự viết
hoàn toàn, và nó mới là chỗ quyết định mô hình nhìn thấy vật ở nhiều kích cỡ.

Backbone trả về bốn tầng C2-C5 với stride 4/8/16/32. Ảnh 640 cho lưới
160x160, 80x80, 40x40, 20x20.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# top1 là độ chính xác trên ImageNet, ghi lại để cân nhắc đánh đổi giữa sức mạnh
# backbone và chi phí tính toán. channels là số kênh của C2-C5; ResNet-50 trở lên
# dùng khối bottleneck nên số kênh gấp bốn lần ResNet-34.
RESNET_SPECS = {
    'resnet34': dict(top1=73.31, channels=[64, 128, 256, 512]),
    'resnet50': dict(top1=80.86, channels=[256, 512, 1024, 2048]),
    'resnet101': dict(top1=81.89, channels=[256, 512, 1024, 2048]),
}


class ResNetBackbone(nn.Module):
    """Bọc ResNet của torchvision để lấy ra bốn tầng đặc trưng thay vì một vector lớp.

    Args:
        arch: tên trong RESNET_SPECS.
        pretrained: có nạp trọng số ImageNet hay không. Tắt khi nạp lại checkpoint
            đã huấn luyện, để khỏi tải thừa.
    """

    def __init__(self, arch='resnet34', pretrained=True):
        super().__init__()
        if arch not in RESNET_SPECS:
            raise ValueError(f"unknown backbone {arch!r}; pick one of {sorted(RESNET_SPECS)}")
        self.arch = arch
        self.out_channels = list(RESNET_SPECS[arch]['channels'])
        weight_enum = models.get_model_weights(arch)
        weights = None
        if pretrained:
            # Ưu tiên bộ trọng số V2 (huấn luyện bằng công thức mới, chính xác hơn),
            # lùi về V1 với những kiến trúc chưa có V2.
            weights = getattr(weight_enum, 'IMAGENET1K_V2', None) or weight_enum.IMAGENET1K_V1
        resnet = models.get_model(arch, weights=weights)
        # Tháo rời ResNet thành từng tầng: bỏ avgpool và fc vì bài toán này cần bản
        # đồ đặc trưng theo không gian, không cần vector phân lớp.
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        """Trả về (c2, c3, c4, c5) ở stride 4, 8, 16, 32."""
        x = self.layer0(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class ResNet34Backbone(ResNetBackbone):
    """Lối tắt cho cấu hình mặc định ban đầu; giữ lại để tương thích ngược."""

    def __init__(self, pretrained=True):
        super().__init__('resnet34', pretrained=pretrained)


class ConvBNAct(nn.Module):
    """Khối Conv - BatchNorm - SiLU, viên gạch của PANet.

    Conv không có bias vì BatchNorm ngay sau đã có tham số dịch riêng; thêm bias là
    thừa tham số mà không thêm khả năng biểu diễn.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        # Identity thay vì None để forward không phải rẽ nhánh.
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class PANet(nn.Module):
    """Path Aggregation Network — trộn đặc trưng theo hai chiều.

    FPN cổ điển chỉ đi từ trên xuống: tầng sâu (giàu ngữ nghĩa, thô về vị trí) được
    truyền xuống tầng nông. PANet thêm một nhánh đi từ dưới lên, đưa thông tin định
    vị sắc nét của tầng nông ngược lên tầng sâu. Với bài này, đó là thứ giúp phân
    biệt cái cốc nhỏ đặt cạnh cái laptop lớn.

    Mọi tầng được ép về cùng `out_channels` để một đầu dự đoán duy nhất dùng chung
    được cho cả bốn tầng.
    """

    def __init__(self, in_channels_list=[64, 128, 256, 512], out_channels=256):
        super().__init__()
        # Nhánh ngang: conv 1x1 chỉ để đổi số kênh, không trộn không gian.
        self.lateral_c5 = ConvBNAct(in_channels_list[3], out_channels, 1, 1, 0)
        self.lateral_c4 = ConvBNAct(in_channels_list[2], out_channels, 1, 1, 0)
        self.lateral_c3 = ConvBNAct(in_channels_list[1], out_channels, 1, 1, 0)
        self.lateral_c2 = ConvBNAct(in_channels_list[0], out_channels, 1, 1, 0)
        # Làm mượt sau khi cộng, để khử hiện tượng răng cưa do phóng to bằng nearest.
        self.smooth_p5 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_p4 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_p3 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_p2 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        # Nhánh đi lên: conv stride 2 để giảm mẫu, thay cho pooling.
        self.down_n2 = ConvBNAct(out_channels, out_channels, 3, 2, 1)
        self.down_n3 = ConvBNAct(out_channels, out_channels, 3, 2, 1)
        self.down_n4 = ConvBNAct(out_channels, out_channels, 3, 2, 1)
        self.smooth_n3 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_n4 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_n5 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self._init_weights()

    def _init_weights(self):
        """Khởi tạo Kaiming cho conv, và BatchNorm khởi đầu ở phép đồng nhất.

        PANet không có trọng số pretrained nên phải tự khởi tạo cho tử tế; để mặc
        định của PyTorch thì tín hiệu bị suy giảm dần qua các tầng.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, c2, c3, c4, c5):
        """Nhận bốn tầng của backbone, trả về bốn tầng đã trộn (n2, n3, n4, n5)."""
        # Lượt 1 - từ trên xuống: ngữ nghĩa của tầng sâu chảy về tầng nông.
        p5 = self.lateral_c5(c5)
        # interpolate theo size=c4.shape[2:] chứ không theo scale_factor=2: với ảnh
        # có cạnh lẻ, nhân đôi kích thước có thể lệch một pixel và phép cộng sẽ hỏng.
        p4 = self.smooth_p4(self.lateral_c4(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest'))
        p3 = self.smooth_p3(self.lateral_c3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest'))
        p2 = self.smooth_p2(self.lateral_c2(c2) + F.interpolate(p3, size=c2.shape[2:], mode='nearest'))
        p5 = self.smooth_p5(p5)
        # Lượt 2 - từ dưới lên: thông tin định vị sắc nét của tầng nông chảy ngược lên.
        n2 = p2
        n3 = self.smooth_n3(p3 + self.down_n2(n2))
        n4 = self.smooth_n4(p4 + self.down_n3(n3))
        n5 = self.smooth_n5(p5 + self.down_n4(n4))
        return n2, n3, n4, n5
