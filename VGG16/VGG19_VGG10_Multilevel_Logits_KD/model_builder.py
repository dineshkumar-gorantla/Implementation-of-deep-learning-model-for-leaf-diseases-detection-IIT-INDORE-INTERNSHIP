import os
import importlib.util

import torch
import torch.nn as nn


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LS_DIR = os.path.join(CURRENT_DIR, "..", "VGG19_VGG10_LS_KD")
LS_DIR = os.path.normpath(LS_DIR)
LS_MODEL_PATH = os.path.join(LS_DIR, "model_builder.py")

spec = importlib.util.spec_from_file_location(
    "vgg19_vgg10_ls_model_builder", LS_MODEL_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load model_builder from {LS_MODEL_PATH}")

_ls_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ls_module)

MyVGG19 = _ls_module.MyVGG19
MyVGG10 = _ls_module.MyVGG10


class MyVGG19_MLLD(MyVGG19):
    """VGG19 teacher with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        features = []
        for layer in self.features:
            x = layer(x)
            features.append(x)

        l1 = features[3]
        l2 = features[7]
        l3 = features[11]

        out = self.classifier(x)

        if return_intermediate:
            return out, l1, l2, l3
        return out


class MyVGG10_MLLD(MyVGG10):
    """VGG10 student with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        features = []
        for layer in self.features:
            x = layer(x)
            features.append(x)

        l1 = features[3]
        l2 = features[7]
        l3 = features[11] if len(features) > 11 else features[-1]

        out = self.classifier(x)

        if return_intermediate:
            return out, l1, l2, l3
        return out


def build_vgg19_teacher(num_classes: int, dropout: float = 0.5):
    """Build VGG19 teacher for MLLD.

    The `dropout` argument is kept for API compatibility but is not passed to
    the underlying `MyVGG19_MLLD` constructor because the base `MyVGG19`
    implementation from the LS KD module does not accept a `dropout` keyword.
    """
    return MyVGG19_MLLD(num_classes=num_classes)


def build_vgg10_student(num_classes: int, dropout: float = 0.5):
    """Build VGG10 student for MLLD.

    The `dropout` argument is kept for API compatibility but is not passed to
    the underlying `MyVGG10_MLLD` constructor because the base `MyVGG10`
    implementation from the LS KD module does not accept a `dropout` keyword.
    """
    return MyVGG10_MLLD(num_classes=num_classes)
