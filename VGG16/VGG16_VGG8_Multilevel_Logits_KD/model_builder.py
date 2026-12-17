import os
import importlib.util

import torch
import torch.nn as nn


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LS_DIR = os.path.join(CURRENT_DIR, "..", "VGG16_VGG8_LS_KD")
LS_DIR = os.path.normpath(LS_DIR)
LS_MODEL_PATH = os.path.join(LS_DIR, "model_builder.py")

spec = importlib.util.spec_from_file_location(
    "vgg16_vgg8_ls_model_builder", LS_MODEL_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load model_builder from {LS_MODEL_PATH}")

_ls_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ls_module)

# LS KD module defines VGG16 and VGG8 classes; wrap them for MLLD.
MyVGG16 = _ls_module.VGG16
MyVGG8 = _ls_module.VGG8


class MyVGG16_MLLD(MyVGG16):
    """VGG16 teacher with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        # Follow the LS VGG16 structure: 5 conv blocks then classifier.
        x1 = self.conv_block_1(x)
        x2 = self.conv_block_2(x1)
        x3 = self.conv_block_3(x2)
        x4 = self.conv_block_4(x3)
        x5 = self.conv_block_5(x4)

        logits = self.classifier(x5)

        if return_intermediate:
            # Use deeper blocks as MLLD feature levels
            l1 = x3
            l2 = x4
            l3 = x5
            return logits, l1, l2, l3
        return logits


class MyVGG8_MLLD(MyVGG8):
    """VGG8 student with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        # Follow the LS VGG8 structure: 5 conv blocks then classifier.
        x1 = self.conv_block_1(x)
        x2 = self.conv_block_2(x1)
        x3 = self.conv_block_3(x2)
        x4 = self.conv_block_4(x3)
        x5 = self.conv_block_5(x4)

        logits = self.classifier(x5)

        if return_intermediate:
            # Use deeper blocks as MLLD feature levels
            l1 = x3
            l2 = x4
            l3 = x5
            return logits, l1, l2, l3
        return logits


def build_vgg16_teacher(num_classes: int, dropout: float = 0.5):
    """Build VGG16 teacher for MLLD.

    The `dropout` argument is passed through to match the LS KD constructor
    signature `VGG16(input_shape, output_shape, dropout)`.
    """
    return MyVGG16_MLLD(input_shape=3, output_shape=num_classes, dropout=dropout)


def build_vgg8_student(num_classes: int, dropout: float = 0.5):
    """Build VGG8 student for MLLD.

    The `dropout` argument is passed through to match the LS KD constructor
    signature `VGG8(input_shape, output_shape, dropout)`.
    """
    return MyVGG8_MLLD(input_shape=3, output_shape=num_classes, dropout=dropout)
