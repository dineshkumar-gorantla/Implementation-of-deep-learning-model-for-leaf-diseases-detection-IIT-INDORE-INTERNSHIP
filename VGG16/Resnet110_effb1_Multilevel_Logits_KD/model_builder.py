"""Model builder for MLLD KD experiments (ResNet110 teacher -> EfficientNetB1 student).

Self-contained: defines ResNet110 and EfficientNetB1 architectures and exposes
`build_resnet110_teacher` and `build_efficientnet_b1_student`.

Both models support `forward(x, return_intermediate: bool = False)`.
When `return_intermediate=True`, they return a 4-tuple:
    (final_logits, level1_feat, level2_feat, level3_feat)
where each level feature is a flattened vector (batch_size, feature_dim)
used by the MLLD KD engine.
"""

import torch
import torch.nn as nn


class BasicBlockCIFAR(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlockCIFAR, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """CIFAR-style ResNet for depths of the form 6n+2 (e.g., 110)."""

    def __init__(self, depth: int, num_classes: int = 1000, dropout: float = 0.5):
        super(ResNetCIFAR, self).__init__()
        assert (depth - 2) % 6 == 0, "Depth should be 6n+2 for CIFAR ResNet"
        n = (depth - 2) // 6
        self.in_planes = 16

        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(BasicBlockCIFAR, 16, n, stride=1)
        self.layer2 = self._make_layer(BasicBlockCIFAR, 32, n, stride=2)
        self.layer3 = self._make_layer(BasicBlockCIFAR, 64, n, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        in_features = 64
        self.fc = nn.Sequential(
            nn.Linear(in_features, 512),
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

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        # Initial conv + BN + ReLU
        x = self.relu(self.bn1(self.conv1(x)))

        # Residual layers
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)

        # Global average pooling for final logits
        out = self.avgpool(x3)
        out = torch.flatten(out, 1)
        logits = self.fc(out)

        if not return_intermediate:
            return logits

        # Intermediate pooled features for MLLD (flattened vectors)
        f1 = torch.flatten(self.avgpool(x1), 1)
        f2 = torch.flatten(self.avgpool(x2), 1)
        f3 = torch.flatten(self.avgpool(x3), 1)

        return logits, f1, f2, f3


class MyResNet110(ResNetCIFAR):
    """ResNet110 teacher with MLLD intermediate outputs support."""

    def __init__(self, num_classes: int = 1000, dropout: float = 0.5):
        super(MyResNet110, self).__init__(depth=110, num_classes=num_classes, dropout=dropout)


class SqueezeExcite(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(SqueezeExcite, self).__init__()
        squeezed_channels = max(1, in_channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, squeezed_channels, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(squeezed_channels, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x)
        return x * scale


class MBConvBlock(nn.Module):
    """Mobile Inverted Bottleneck Convolution with SE and residual."""

    def __init__(
        self,
        in_channels,
        out_channels,
        expand_ratio,
        kernel_size,
        stride,
        se_reduction=4,
        drop_connect_rate=0.0,
    ):
        super(MBConvBlock, self).__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.drop_connect_rate = drop_connect_rate

        hidden_dim = in_channels * expand_ratio
        self.use_residual = self.stride == 1 and in_channels == out_channels

        layers = []

        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.SiLU(inplace=True))

        layers.append(
            nn.Conv2d(
                hidden_dim if expand_ratio != 1 else in_channels,
                hidden_dim if expand_ratio != 1 else in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=hidden_dim if expand_ratio != 1 else in_channels,
                bias=False,
            )
        )
        layers.append(
            nn.BatchNorm2d(hidden_dim if expand_ratio != 1 else in_channels)
        )
        layers.append(nn.SiLU(inplace=True))

        self.conv_dw = nn.Sequential(*layers)

        self.se = SqueezeExcite(
            in_channels=hidden_dim if expand_ratio != 1 else in_channels,
            reduction=se_reduction,
        )

        self.project_conv = nn.Sequential(
            nn.Conv2d(
                hidden_dim if expand_ratio != 1 else in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    def drop_connect(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_connect_rate == 0.0:
            return x
        keep_prob = 1.0 - self.drop_connect_rate
        batch_size = x.shape[0]
        random_tensor = keep_prob + torch.rand(
            [batch_size, 1, 1, 1], dtype=x.dtype, device=x.device
        )
        binary_mask = torch.floor(random_tensor)
        x = x / keep_prob * binary_mask
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv_dw(x)
        out = self.se(out)
        out = self.project_conv(out)

        if self.use_residual:
            out = self.drop_connect(out)
            out = out + identity

        return out


class MyEfficientNetB1(nn.Module):
    """EfficientNet-B1-like student with MLLD intermediate outputs support."""

    def __init__(self, num_classes: int = 1000, dropout: float = 0.5, drop_connect_rate: float = 0.2):
        super(MyEfficientNetB1, self).__init__()

        out_channels = 32
        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        in_channels = out_channels

        block_configs = [
            (1, 16, 2, 1, 3),
            (6, 24, 3, 2, 3),
            (6, 40, 3, 2, 5),
            (6, 80, 4, 2, 3),
            (6, 112, 4, 1, 5),
            (6, 192, 5, 2, 5),
            (6, 320, 2, 1, 3),
        ]

        blocks = []
        total_blocks = sum(c[2] for c in block_configs)
        block_idx = 0

        for (expand_ratio, c, num_blocks, stride, k) in block_configs:
            for b in range(num_blocks):
                block_stride = stride if b == 0 else 1
                drop_rate = drop_connect_rate * float(block_idx) / total_blocks
                blocks.append(
                    MBConvBlock(
                        in_channels=in_channels,
                        out_channels=c,
                        expand_ratio=expand_ratio,
                        kernel_size=k,
                        stride=block_stride,
                        se_reduction=4,
                        drop_connect_rate=drop_rate,
                    )
                )
                in_channels = c
                block_idx += 1

        self.blocks = nn.Sequential(*blocks)

        head_channels = 1280
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(head_channels, num_classes),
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
        # Stem
        x = self.stem(x)

        # Level 1 feature right after stem
        if return_intermediate:
            f1 = torch.flatten(self.avgpool(x), 1)

        # MBConv blocks - capture middle feature as level 2
        mid_index = len(self.blocks) // 2
        f2 = None
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if return_intermediate and idx == mid_index:
                f2 = torch.flatten(self.avgpool(x), 1)

        # Head and final pooled feature as level 3
        x = self.head(x)
        if return_intermediate:
            f3_feat = self.avgpool(x)
            f3 = torch.flatten(f3_feat, 1)
            logits = self.classifier(f3_feat)
            # Ensure f2 captured; if not (edge case), fallback to f3
            if f2 is None:
                f2 = f3
            return logits, f1, f2, f3

        # Standard forward (no intermediate outputs)
        x = self.avgpool(x)
        logits = self.classifier(x)
        return logits


def build_resnet110_teacher(num_classes: int, dropout: float = 0.5) -> nn.Module:
    """Factory for ResNet110 teacher model (MLLD-ready)."""
    return MyResNet110(num_classes=num_classes, dropout=dropout)


def build_efficientnet_b1_student(num_classes: int, dropout: float = 0.5) -> nn.Module:
    """Factory for EfficientNetB1 student model (MLLD-ready)."""
    return MyEfficientNetB1(num_classes=num_classes, dropout=dropout)
