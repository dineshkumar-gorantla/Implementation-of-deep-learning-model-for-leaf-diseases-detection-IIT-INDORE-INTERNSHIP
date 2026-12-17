import os
import importlib.util

import torch
import torch.nn as nn


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LS_DIR = os.path.join(CURRENT_DIR, "..", "Resnet110_Resnet32_LS_KD")
LS_DIR = os.path.normpath(LS_DIR)
LS_MODEL_PATH = os.path.join(LS_DIR, "model_builder.py")

spec = importlib.util.spec_from_file_location(
    "resnet110_resnet32_ls_model_builder", LS_MODEL_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load model_builder from {LS_MODEL_PATH}")

_ls_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ls_module)

MyResNet110 = _ls_module.MyResNet110
MyResNet32 = _ls_module.MyResNet32


class MyResNet110_MLLD(MyResNet110):
    """ResNet110 teacher with intermediate feature outputs for MLLD."""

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
        out = torch.flatten(out, 1)
        out = self.fc(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


class MyResNet32_MLLD(MyResNet32):
    """ResNet32 student with intermediate feature outputs for MLLD."""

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
        out = torch.flatten(out, 1)
        out = self.fc(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


def build_resnet110_teacher(num_classes: int, dropout: float = 0.5):
    """Build ResNet110 teacher for MLLD.

    The `dropout` argument is kept for API compatibility but is not passed to
    the underlying `MyResNet110_MLLD` constructor because the base
    `MyResNet110` implementation does not accept a `dropout` keyword.
    """
    return MyResNet110_MLLD(num_classes=num_classes)


def build_resnet32_student(num_classes: int, dropout: float = 0.5):
    """Build ResNet32 student for MLLD.

    The `dropout` argument is kept for API compatibility but is not passed to
    the underlying `MyResNet32_MLLD` constructor because the base
    `MyResNet32` implementation does not accept a `dropout` keyword.
    """
    return MyResNet32_MLLD(num_classes=num_classes)
