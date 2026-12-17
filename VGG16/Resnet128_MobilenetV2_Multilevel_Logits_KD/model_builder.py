"""Model builder for MLLD KD experiments (ResNet128 teacher -> MobileNetV2 student).

Self-contained: defines MyResNet128 and MyMobileNetV2 architectures and exposes
`build_resnet128_teacher` and `build_mobilenetv2_student`.

Both models support `forward(x, return_intermediate: bool = False)`.
When `return_intermediate=True`, they return a 4-tuple:
    (final_logits, level1_feat, level2_feat, level3_feat)
where each level feature is a flattened vector (batch_size, feature_dim)
used by the MLLD KD engine.
"""

import torch
import torch.nn as nn


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        width = out_channels

        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)

        self.conv2 = nn.Conv2d(
            width, width, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(width)

        self.conv3 = nn.Conv2d(
            width, out_channels * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class MyResNet128(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.5):
        super().__init__()

        self.in_channels = 64
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 23, stride=2)
        self.layer4 = self._make_layer(512, 12, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * Bottleneck.expansion, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _make_layer(self, out_channels, blocks, stride):
        downsample = None
        out_channels_expanded = out_channels * Bottleneck.expansion

        if stride != 1 or self.in_channels != out_channels_expanded:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels_expanded,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels_expanded),
            )

        layers = []
        layers.append(
            Bottleneck(
                in_channels=self.in_channels,
                out_channels=out_channels,
                stride=stride,
                downsample=downsample,
            )
        )
        self.in_channels = out_channels_expanded

        for _ in range(1, blocks):
            layers.append(
                Bottleneck(
                    in_channels=self.in_channels,
                    out_channels=out_channels,
                    stride=1,
                    downsample=None,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        p4 = self.avgpool(x4)
        logits = self.classifier(p4)

        if not return_intermediate:
            return logits

        f1 = torch.flatten(self.avgpool(x2), 1)
        f2 = torch.flatten(self.avgpool(x3), 1)
        f3 = torch.flatten(p4, 1)

        return logits, f1, f2, f3


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        assert stride in [1, 2]
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_channels, hidden_dim, kernel_size=1))
        layers.append(
            ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim)
        )
        layers.append(nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MyMobileNetV2(nn.Module):
    """MobileNetV2-like student with MLLD intermediate outputs support."""

    def __init__(self, num_classes=1000, width_mult=1.0, dropout=0.5):
        super().__init__()

        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        input_channel = int(32 * width_mult)
        last_channel = int(1280 * max(1.0, width_mult))

        features = [
            ConvBNReLU(3, input_channel, stride=2),
        ]

        self.stage_boundaries = []
        block_idx = 0

        for t, c, n, s in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(
                    InvertedResidual(input_channel, output_channel, stride, expand_ratio=t)
                )
                input_channel = output_channel
                block_idx += 1
            self.stage_boundaries.append(len(features))

        features.append(
            ConvBNReLU(input_channel, last_channel, kernel_size=1, stride=1)
        )

        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(last_channel, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        x = self.features[0](x)

        if not return_intermediate:
            x = self.features[1:](x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x

        f1 = f2 = None
        for idx, layer in enumerate(self.features[1:], start=1):
            x = layer(x)
            if idx == self.stage_boundaries[1]:
                f1 = torch.flatten(self.avgpool(x), 1)
            if idx == self.stage_boundaries[3]:
                f2 = torch.flatten(self.avgpool(x), 1)

        pooled = self.avgpool(x)
        f3 = torch.flatten(pooled, 1)
        logits = self.classifier(f3)

        if f1 is None:
            f1 = f3
        if f2 is None:
            f2 = f3

        return logits, f1, f2, f3


def build_resnet128_teacher(num_classes: int, dropout: float = 0.5):
    """Factory for ResNet128 teacher model (MLLD-ready)."""
    return MyResNet128(num_classes=num_classes, dropout=dropout)


def build_mobilenetv2_student(num_classes: int, dropout: float = 0.5):
    """Factory for MobileNetV2 student model (MLLD-ready)."""
    return MyMobileNetV2(num_classes=num_classes, dropout=dropout)
