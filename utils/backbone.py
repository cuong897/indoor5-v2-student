import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

RESNET_SPECS = {
    'resnet34': dict(top1=73.31, channels=[64, 128, 256, 512]),
    'resnet50': dict(top1=80.86, channels=[256, 512, 1024, 2048]),
    'resnet101': dict(top1=81.89, channels=[256, 512, 1024, 2048]),
}


class ResNetBackbone(nn.Module):

    def __init__(self, arch='resnet34', pretrained=True):
        super().__init__()
        if arch not in RESNET_SPECS:
            raise ValueError(f"unknown backbone {arch!r}; pick one of {sorted(RESNET_SPECS)}")
        self.arch = arch
        self.out_channels = list(RESNET_SPECS[arch]['channels'])
        weight_enum = models.get_model_weights(arch)
        weights = None
        if pretrained:
            weights = getattr(weight_enum, 'IMAGENET1K_V2', None) or weight_enum.IMAGENET1K_V1
        resnet = models.get_model(arch, weights=weights)
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x = self.layer0(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class ResNet34Backbone(ResNetBackbone):

    def __init__(self, pretrained=True):
        super().__init__('resnet34', pretrained=pretrained)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class PANet(nn.Module):
    def __init__(self, in_channels_list=[64, 128, 256, 512], out_channels=256):
        super().__init__()
        self.lateral_c5 = ConvBNAct(in_channels_list[3], out_channels, 1, 1, 0)
        self.lateral_c4 = ConvBNAct(in_channels_list[2], out_channels, 1, 1, 0)
        self.lateral_c3 = ConvBNAct(in_channels_list[1], out_channels, 1, 1, 0)
        self.lateral_c2 = ConvBNAct(in_channels_list[0], out_channels, 1, 1, 0)
        self.smooth_p5 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_p4 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_p3 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_p2 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.down_n2 = ConvBNAct(out_channels, out_channels, 3, 2, 1)
        self.down_n3 = ConvBNAct(out_channels, out_channels, 3, 2, 1)
        self.down_n4 = ConvBNAct(out_channels, out_channels, 3, 2, 1)
        self.smooth_n3 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_n4 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self.smooth_n5 = ConvBNAct(out_channels, out_channels, 3, 1, 1)
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, c2, c3, c4, c5):
        p5 = self.lateral_c5(c5)
        p4 = self.smooth_p4(self.lateral_c4(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest'))
        p3 = self.smooth_p3(self.lateral_c3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest'))
        p2 = self.smooth_p2(self.lateral_c2(c2) + F.interpolate(p3, size=c2.shape[2:], mode='nearest'))
        p5 = self.smooth_p5(p5)
        n2 = p2
        n3 = self.smooth_n3(p3 + self.down_n2(n2))
        n4 = self.smooth_n4(p4 + self.down_n3(n3))
        n5 = self.smooth_n5(p5 + self.down_n4(n4))
        return n2, n3, n4, n5
