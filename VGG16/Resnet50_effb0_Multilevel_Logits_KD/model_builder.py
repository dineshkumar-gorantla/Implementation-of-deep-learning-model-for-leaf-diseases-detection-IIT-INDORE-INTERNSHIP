import torch
import torch.nn as nn
import sys
from pathlib import Path

# Ensure project root (containing Resnet50_effb0_Efficient_Logits_KD) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from Resnet50_effb0_Efficient_Logits_KD.model_builder import MyResNet50, MyEfficientNetB0


class MyResNet50_MLLD(MyResNet50):
    """ResNet50 teacher with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        l1 = self.layer1(x)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)

        out = self.avgpool(l4)
        out = self.classifier(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


class MyEfficientNetB0_MLLD(MyEfficientNetB0):
    """EfficientNetB0 student with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        x = self.stem(x)

        l1 = None
        l2 = None
        l3 = None

        feat = x
        block_idx = 0
        for idx, block in enumerate(self.blocks):
            feat = block(feat)
            if idx == 1:
                l1 = feat
            elif idx == 4:
                l2 = feat
            elif idx == len(self.blocks) - 2:
                l3 = feat

        feat = self.head(feat)
        feat = self.avgpool(feat)
        out = self.classifier(feat)

        if return_intermediate:
            return out, l1, l2, l3
        return out


def build_resnet50_teacher(num_classes: int, dropout: float = 0.5):
    return MyResNet50_MLLD(num_classes=num_classes, dropout=dropout)


def build_efficientnet_b0_student(num_classes: int, dropout: float = 0.5):
    return MyEfficientNetB0_MLLD(num_classes=num_classes, dropout=dropout)
