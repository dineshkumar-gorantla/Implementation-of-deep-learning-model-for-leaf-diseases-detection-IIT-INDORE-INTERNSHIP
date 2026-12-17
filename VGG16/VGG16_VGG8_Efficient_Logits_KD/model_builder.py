"""Teacher and student model definitions for VGG16_VGG8 Efficient Logits KD."""

import torch
import torch.nn as nn


class VGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_convs):
        super().__init__()
        layers = []
        for i in range(num_convs):
            layers.append(
                nn.Conv2d(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                )
            )
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VGG16(nn.Module):
    def __init__(self, input_shape: int, output_shape: int, dropout: float):
        super().__init__()
        self.conv_block_1 = VGGBlock(input_shape, 64, num_convs=2)
        self.conv_block_2 = VGGBlock(64, 128, num_convs=2)
        self.conv_block_3 = VGGBlock(128, 256, num_convs=3)
        self.conv_block_4 = VGGBlock(256, 512, num_convs=3)
        self.conv_block_5 = VGGBlock(512, 512, num_convs=3)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.conv_block_3(x)
        x = self.conv_block_4(x)
        x = self.conv_block_5(x)
        x = self.classifier(x)
        return x


class VGG8(nn.Module):
    """Student: 8-conv VGG: [1,1,2,2,2] convs per block."""

    def __init__(self, input_shape: int, output_shape: int, dropout: float):
        super().__init__()
        self.conv_block_1 = VGGBlock(input_shape, 64, num_convs=1)
        self.conv_block_2 = VGGBlock(64, 128, num_convs=1)
        self.conv_block_3 = VGGBlock(128, 256, num_convs=2)
        self.conv_block_4 = VGGBlock(256, 512, num_convs=2)
        self.conv_block_5 = VGGBlock(512, 512, num_convs=2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.conv_block_3(x)
        x = self.conv_block_4(x)
        x = self.conv_block_5(x)
        x = self.classifier(x)
        return x


def build_vgg16_teacher(num_classes: int, dropout: float = 0.5) -> nn.Module:
    return VGG16(input_shape=3, output_shape=num_classes, dropout=dropout)


def build_vgg8_student(num_classes: int, dropout: float = 0.5) -> nn.Module:
    return VGG8(input_shape=3, output_shape=num_classes, dropout=dropout)
