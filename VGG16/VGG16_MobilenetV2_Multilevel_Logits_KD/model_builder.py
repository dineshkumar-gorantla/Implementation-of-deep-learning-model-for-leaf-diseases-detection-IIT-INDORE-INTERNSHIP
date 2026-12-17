"""Model builder for MLLD KD experiments (VGG16 teacher -> MobileNetV2 student).

Self-contained: defines VGG16 and MobileNetV2 architectures and exposes
`build_vgg16_teacher` and `build_mobilenetv2_student`.

Both models support `forward(x, return_intermediate: bool = False)`.
When `return_intermediate=True`, they return a 4-tuple:
    (final_logits, level1_feat, level2_feat, level3_feat)
where each level feature is a flattened vector (batch_size, feature_dim)
used by the MLLD KD engine.
"""

import torch
import torch.nn as nn


class VGG16(nn.Module):
    """Creates the VGG16 architecture with MLLD intermediate outputs support."""

    def __init__(self, input_shape: int, output_shape: int, dropout: float) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding="same",
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding="same",
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv_block_4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv_block_5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=512 * 7 * 7, out_features=4096),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=4096, out_features=4096),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=4096, out_features=output_shape),
        )

    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        x1 = self.conv_block_1(x)
        x2 = self.conv_block_2(x1)
        x3 = self.conv_block_3(x2)
        x4 = self.conv_block_4(x3)
        x5 = self.conv_block_5(x4)

        # Use pooled features of deeper blocks for stability
        p3 = self.avgpool(x3)
        p4 = self.avgpool(x4)
        p5 = self.avgpool(x5)

        logits = self.classifier(p5)

        if not return_intermediate:
            return logits

        f1 = torch.flatten(p3, 1)
        f2 = torch.flatten(p4, 1)
        f3 = torch.flatten(p5, 1)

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
    """Inverted residual block used in MobileNetV2."""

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

        self.stage_boundaries = []  # indices where stages end for intermediate features
        total_blocks = sum(c[2] for c in inverted_residual_setting)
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
        # First stem conv
        x = self.features[0](x)

        if not return_intermediate:
            x = self.features[1:](x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x

        # With intermediates: capture at three stage boundaries
        f1 = f2 = f3 = None
        for idx, layer in enumerate(self.features[1:], start=1):
            x = layer(x)
            if idx == self.stage_boundaries[1]:  # after stage 2 (e.g., 24/32 channels)
                f1 = torch.flatten(self.avgpool(x), 1)
            if idx == self.stage_boundaries[3]:  # after stage 4
                f2 = torch.flatten(self.avgpool(x), 1)

        # Last conv already applied in loop; final pooled feature is f3
        pooled = self.avgpool(x)
        f3 = torch.flatten(pooled, 1)
        logits = self.classifier(f3)

        # Fallbacks in edge cases
        if f1 is None:
            f1 = f3
        if f2 is None:
            f2 = f3

        return logits, f1, f2, f3


def build_vgg16_teacher(num_classes: int, dropout: float = 0.5):
    """Factory for VGG16 teacher model (MLLD-ready)."""
    return VGG16(input_shape=3, output_shape=num_classes, dropout=dropout)


def build_mobilenetv2_student(num_classes: int, dropout: float = 0.5):
    """Factory for MobileNetV2 student model (MLLD-ready)."""
    return MyMobileNetV2(num_classes=num_classes, dropout=dropout)
