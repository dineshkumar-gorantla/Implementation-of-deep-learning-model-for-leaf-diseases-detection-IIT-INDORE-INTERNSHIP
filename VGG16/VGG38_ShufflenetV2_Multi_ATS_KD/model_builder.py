"""Model builder for KD experiments (VGG38 teacher -> ShuffleNetV2 student)."""

import torch
import torch.nn as nn


class VGG38(nn.Module):
    """Custom deeper VGG-like teacher network (VGG38)."""

    def __init__(self, input_shape: int, output_shape: int, dropout: float) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, 64, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding="same"),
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
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(dropout),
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


class ShuffleNetV2Unit(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        branch_features = out_channels // 2

        if stride == 1:
            self.branch1 = None
            self.branch2 = nn.Sequential(
                nn.Conv2d(branch_features, branch_features, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    branch_features,
                    branch_features,
                    3,
                    stride,
                    1,
                    groups=branch_features,
                    bias=False,
                ),
                nn.BatchNorm2d(branch_features),
                nn.Conv2d(branch_features, branch_features, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    3,
                    stride,
                    1,
                    groups=in_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, branch_features, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, branch_features, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    branch_features,
                    branch_features,
                    3,
                    stride,
                    1,
                    groups=branch_features,
                    bias=False,
                ),
                nn.BatchNorm2d(branch_features),
                nn.Conv2d(branch_features, branch_features, 1, 1, 0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )

    def channel_shuffle(self, x, groups: int = 2):
        batchsize, num_channels, height, width = x.size()
        channels_per_group = num_channels // groups
        x = x.view(batchsize, groups, channels_per_group, height, width)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(batchsize, -1, height, width)
        return x

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        out = self.channel_shuffle(out)
        return out


class ShuffleNetV2(nn.Module):
    def __init__(self, num_classes: int = 1000, stages_out_channels=None):
        super().__init__()
        if stages_out_channels is None:
            stages_out_channels = [24, 116, 232, 464, 1024]

        input_channels = 3
        output_channels = stages_out_channels[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )
        input_channels = output_channels
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stage2 = self._make_stage(input_channels, stages_out_channels[1], 4)
        input_channels = stages_out_channels[1]
        self.stage3 = self._make_stage(input_channels, stages_out_channels[2], 8)
        input_channels = stages_out_channels[2]
        self.stage4 = self._make_stage(input_channels, stages_out_channels[3], 4)
        input_channels = stages_out_channels[3]

        output_channels = stages_out_channels[4]
        self.conv5 = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

        self.globalpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(output_channels, num_classes)

    def _make_stage(self, input_channels, output_channels, repeat):
        layers = []
        layers.append(ShuffleNetV2Unit(input_channels, output_channels, stride=2))
        for _ in range(repeat - 1):
            layers.append(ShuffleNetV2Unit(output_channels, output_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = self.globalpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def build_vgg38_teacher(num_classes: int, dropout: float = 0.5):
    return VGG38(input_shape=3, output_shape=num_classes, dropout=dropout)


def build_shufflenetv2_student(num_classes: int):
    return ShuffleNetV2(num_classes=num_classes)
