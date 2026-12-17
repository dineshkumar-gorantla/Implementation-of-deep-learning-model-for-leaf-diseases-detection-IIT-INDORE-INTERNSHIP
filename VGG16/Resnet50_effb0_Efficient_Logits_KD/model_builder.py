import torch
import torch.nn as nn


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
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


class MyResNet50(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.5):
        super(MyResNet50, self).__init__()

        self.in_channels = 64
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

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

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.classifier(x)
        return x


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

    def forward(self, x):
        scale = self.se(x)
        return x * scale


class MBConvBlock(nn.Module):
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
        self.use_residual = (self.stride == 1 and in_channels == out_channels)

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
        layers.append(nn.BatchNorm2d(hidden_dim if expand_ratio != 1 else in_channels))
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

    def drop_connect(self, x):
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

    def forward(self, x):
        identity = x

        out = self.conv_dw(x)
        out = self.se(out)
        out = self.project_conv(out)

        if self.use_residual:
            out = self.drop_connect(out)
            out = out + identity

        return out


class MyEfficientNetB0(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.5, drop_connect_rate=0.2):
        super(MyEfficientNetB0, self).__init__()

        out_channels = 32
        self.stem = nn.Sequential(
            nn.Conv2d(3, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        in_channels = out_channels

        block_configs = [
            (1, 16, 1, 1, 3),
            (6, 24, 2, 2, 3),
            (6, 40, 2, 2, 5),
            (6, 80, 3, 2, 3),
            (6, 112, 3, 1, 5),
            (6, 192, 4, 2, 5),
            (6, 320, 1, 1, 3),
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
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


def build_resnet50_teacher(num_classes: int, dropout: float = 0.5):
    return MyResNet50(num_classes=num_classes, dropout=dropout)


def build_efficientnet_b0_student(num_classes: int, dropout: float = 0.5):
    return MyEfficientNetB0(num_classes=num_classes, dropout=dropout)

