# SPDX-License-Identifier: BSD-3-Clause
# TorchVision-compatible ResNet18 reference; upstream attribution retained.
# Copyright (c) Soumith Chintala 2016. All rights reserved.
# Modified by Triton2TPU contributors: standalone definition and documentation.
# Full license: licenses/TorchVision-0.25.0.txt in the source distribution.
"""用 PyTorch 展开 ResNet18，层名称兼容 TorchVision 的官方预训练权重。"""
import torch
from torch import nn


class BasicBlock(nn.Module):
    """残差块：主分支两次卷积，再与 shortcut 相加。"""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 当空间尺寸或通道数变化时，用 1×1 卷积对齐 shortcut。
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        # Stem：[N,3,224,224] → [N,64,56,56]。
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 四个 stage，每个 stage 含两个 BasicBlock。
        self.layer1 = self._make_layer(64, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        self.layer4 = self._make_layer(256, 512, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _make_layer(in_channels, out_channels, stride):
        return nn.Sequential(
            BasicBlock(in_channels, out_channels, stride),
            BasicBlock(out_channels, out_channels),
        )

    def forward(self, x):
        x = self.conv1(x)      # [N,64,112,112]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)    # [N,64,56,56]

        x = self.layer1(x)     # [N,64,56,56]
        x = self.layer2(x)     # [N,128,28,28]
        x = self.layer3(x)     # [N,256,14,14]
        x = self.layer4(x)     # [N,512,7,7]

        x = self.avgpool(x)    # [N,512,1,1]
        x = torch.flatten(x, 1)  # [N,512]
        x = self.fc(x)         # [N,1000]，未经过 softmax 的类别分数。
        return x
