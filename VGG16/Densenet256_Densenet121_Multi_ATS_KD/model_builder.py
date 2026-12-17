"""Models for DenseNet256 -> DenseNet121 Multi-ATS KD.

This file is self-contained and defines the teacher (DenseNet256)
and student (DenseNet121) models, along with build functions
used by the Multi-ATS experiment.
"""

import torch
import torch.nn as nn


class _DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate, bn_size=4, drop_rate=0.0):
        super().__init__()
        inter_channels = bn_size * growth_rate
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, stride=1, bias=False)

        self.norm2 = nn.BatchNorm2d(inter_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(inter_channels, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)

        self.drop_rate = drop_rate
        self.dropout = nn.Dropout2d(p=drop_rate) if drop_rate > 0.0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new_features = self.conv1(self.relu1(self.norm1(x)))
        new_features = self.conv2(self.relu2(self.norm2(new_features)))
        if self.dropout is not None:
            new_features = self.dropout(new_features)
        return torch.cat([x, new_features], 1)


class _DenseBlock(nn.Module):
    def __init__(self, num_layers, in_channels, growth_rate, bn_size=4, drop_rate=0.0):
        super().__init__()
        layers = []
        channels = in_channels
        for _ in range(num_layers):
            layer = _DenseLayer(channels, growth_rate, bn_size, drop_rate)
            layers.append(layer)
            channels += growth_rate
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _Transition(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(self.relu(self.norm(x)))
        x = self.pool(x)
        return x


class MyDenseNet(nn.Module):
    def __init__(self, block_layers, growth_rate=32, reduction=0.5, num_classes=1000, drop_rate: float = 0.0):
        super().__init__()
        self.growth_rate = growth_rate
        self.drop_rate = drop_rate

        num_init_features = 64
        self.features = nn.Sequential(
            nn.Conv2d(3, num_init_features, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(num_init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        num_features = num_init_features
        blocks = []
        for i, num_layers in enumerate(block_layers):
            block = _DenseBlock(num_layers, num_features, growth_rate, drop_rate=drop_rate)
            blocks.append(block)
            num_features = num_features + num_layers * growth_rate
            if i != len(block_layers) - 1:
                out_features = int(num_features * reduction)
                trans = _Transition(num_features, out_features)
                blocks.append(trans)
                num_features = out_features

        self.denseblocks = nn.Sequential(*blocks)

        self.norm_final = nn.BatchNorm2d(num_features)
        self.relu_final = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.denseblocks(x)
        x = self.relu_final(self.norm_final(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class MyDenseNet256(MyDenseNet):
    def __init__(self, num_classes: int = 1000, dropout: float = 0.0):
        super().__init__(
            block_layers=[8, 16, 32, 8],
            growth_rate=32,
            reduction=0.5,
            num_classes=num_classes,
            drop_rate=dropout,
        )


class MyDenseNet121(MyDenseNet):
    def __init__(self, num_classes: int = 1000, dropout: float = 0.0):
        super().__init__(
            block_layers=[6, 12, 24, 6],
            growth_rate=32,
            reduction=0.5,
            num_classes=num_classes,
            drop_rate=dropout,
        )


def build_densenet256_teacher(num_classes: int, dropout: float = 0.0) -> nn.Module:
    """Builds the DenseNet256 teacher model.

    Args:
        num_classes: number of output classes.
        dropout: dropout rate applied in dense layers (default 0.0).
    """

    return MyDenseNet256(num_classes=num_classes, dropout=dropout)


def build_densenet121_student(num_classes: int, dropout: float = 0.0) -> nn.Module:
    """Builds the DenseNet121 student model.

    Args:
        num_classes: number of output classes.
        dropout: dropout rate applied in dense layers (default 0.0).
    """

    return MyDenseNet121(num_classes=num_classes, dropout=dropout)
