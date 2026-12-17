import os
import importlib.util

import torch
import torch.nn as nn


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LS_DIR = os.path.join(CURRENT_DIR, "..", "Resnet50_Resnet20_LS_KD")
LS_DIR = os.path.normpath(LS_DIR)
LS_MODEL_PATH = os.path.join(LS_DIR, "model_builder.py")

spec = importlib.util.spec_from_file_location(
    "resnet50_resnet20_ls_model_builder", LS_MODEL_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load model_builder from {LS_MODEL_PATH}")

_ls_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ls_module)

MyResNet50 = _ls_module.MyResNet50
MyResNet20 = _ls_module.MyResNet20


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
        # Match LS_KD MyResNet forward: flatten then fully-connected layer
        out = torch.flatten(out, 1)
        out = self.fc(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


class MyResNet20_MLLD(MyResNet20):
    """ResNet20 student with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        l1 = self.layer1(x)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        # Use full network depth for classification so that the final
        # feature dimension matches the existing fc layer (512 channels).
        l4 = self.layer4(l3)

        out = self.avgpool(l4)
        # Match LS_KD MyResNet forward: flatten then fully-connected layer
        out = torch.flatten(out, 1)
        out = self.fc(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


def build_resnet50_teacher(num_classes: int, dropout: float = 0.5):
    # The underlying MyResNet50 from LS_KD only accepts num_classes.
    # Keep the dropout argument for API compatibility but do not pass it through.
    return MyResNet50_MLLD(num_classes=num_classes)


def build_resnet20_student(num_classes: int, dropout: float = 0.5):
    # The underlying MyResNet20 from LS_KD only accepts num_classes.
    # Keep the dropout argument for API compatibility but do not pass it through.
    return MyResNet20_MLLD(num_classes=num_classes)
