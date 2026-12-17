"""Model builder for KD experiments (VGG38 teacher -> ShuffleNetV2 student)."""

import torch
import torch.nn as nn


class MyVGG38(nn.Module):
    """Custom deeper VGG-style teacher network (VGG38)."""

    def __init__(self, num_classes=1000, dropout=0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1 (3 conv)
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2 (3 conv)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3 (6 conv)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4 (6 conv)
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 5 (6 conv)
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def channel_shuffle(x, groups: int):
    batchsize, num_channels, height, width = x.size()
    assert num_channels % groups == 0
    channels_per_group = num_channels // groups

    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 groups=1, act="relu"):
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if act == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif act == "relu6":
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class ShuffleUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        assert stride in [1, 2]
        self.stride = stride

        branch_features = out_channels // 2

        if self.stride == 1:
            assert in_channels == out_channels
            self.branch2 = nn.Sequential(
                ConvBNAct(branch_features, branch_features, 1, 1, 0, act="relu"),
                ConvBNAct(branch_features, branch_features, 3, 1, 1,
                          groups=branch_features, act=None),
                ConvBNAct(branch_features, branch_features, 1, 1, 0, act="relu"),
            )
        else:
            self.branch1 = nn.Sequential(
                ConvBNAct(in_channels, in_channels, 3, stride, 1,
                          groups=in_channels, act=None),
                ConvBNAct(in_channels, branch_features, 1, 1, 0, act="relu"),
            )

            self.branch2 = nn.Sequential(
                ConvBNAct(in_channels, branch_features, 1, 1, 0, act="relu"),
                ConvBNAct(branch_features, branch_features, 3, stride, 1,
                          groups=branch_features, act=None),
                ConvBNAct(branch_features, branch_features, 1, 1, 0, act="relu"),
            )

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        out = channel_shuffle(out, groups=2)
        return out


class MyShuffleNetV2(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.5):
        super().__init__()

        stages_out_channels = [24, 116, 232, 464, 1024]
        stage_repeats = [4, 8, 4]

        input_channels = 3
        output_channels = stages_out_channels[0]

        self.conv1 = ConvBNAct(input_channels, output_channels,
                               kernel_size=3, stride=2, padding=1, act="relu")
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        input_channels = output_channels
        stage_channels = stages_out_channels[1:4]

        self.stage2 = self._make_stage(input_channels, stage_channels[0],
                                       repeat=stage_repeats[0])
        input_channels = stage_channels[0]
        self.stage3 = self._make_stage(input_channels, stage_channels[1],
                                       repeat=stage_repeats[1])
        input_channels = stage_channels[1]
        self.stage4 = self._make_stage(input_channels, stage_channels[2],
                                       repeat=stage_repeats[2])
        input_channels = stage_channels[2]

        self.conv5 = ConvBNAct(input_channels, stages_out_channels[-1],
                               kernel_size=1, stride=1, padding=0, act="relu")
        self.globalpool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(stages_out_channels[-1], num_classes),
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

    def _make_stage(self, in_channels, out_channels, repeat):
        layers = []
        layers.append(ShuffleUnit(in_channels, out_channels, stride=2))
        for _ in range(repeat - 1):
            layers.append(ShuffleUnit(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = self.globalpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class MyVGG38Teacher(MyVGG38):
    """Wrapper to keep teacher API consistent across experiments."""

    def __init__(self, num_classes: int, dropout: float = 0.5, in_channels: int = 3):
        super().__init__(num_classes=num_classes, dropout=dropout)


def build_vgg38_teacher(num_classes: int, dropout: float = 0.5) -> nn.Module:
    return MyVGG38Teacher(num_classes=num_classes, dropout=dropout, in_channels=3)


def build_shufflenetv2_student(num_classes: int, dropout: float = 0.5) -> nn.Module:
    return MyShuffleNetV2(num_classes=num_classes, dropout=dropout)
