import os
import importlib.util

import torch
import torch.nn as nn


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LS_DIR = os.path.join(CURRENT_DIR, "..", "Densenet256_Densenet121_LS_KD")
LS_DIR = os.path.normpath(LS_DIR)
LS_MODEL_PATH = os.path.join(LS_DIR, "model_builder.py")

spec = importlib.util.spec_from_file_location(
    "densenet256_densenet121_ls_model_builder", LS_MODEL_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load model_builder from {LS_MODEL_PATH}")

_ls_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_ls_module)

MyDenseNet256 = _ls_module.MyDenseNet256
MyDenseNet121 = _ls_module.MyDenseNet121


class MyDenseNet256_MLLD(MyDenseNet256):
    """DenseNet256 teacher with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        # Follow base MyDenseNet forward: features -> denseblocks -> norm/avgpool/classifier
        x = self.features(x)

        dense_features = []
        for block in self.denseblocks:
            x = block(x)
            dense_features.append(x)

        # pick three intermediate feature maps from the dense/transition stack
        l1 = dense_features[len(dense_features) // 4]
        l2 = dense_features[len(dense_features) // 2]
        l3 = dense_features[3 * len(dense_features) // 4]

        x = self.relu_final(self.norm_final(x))
        x = self.avgpool(x)
        out = torch.flatten(x, 1)
        out = self.classifier(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


class MyDenseNet121_MLLD(MyDenseNet121):
    """DenseNet121 student with intermediate feature outputs for MLLD."""

    def forward(self, x, return_intermediate: bool = False):
        # Follow base MyDenseNet forward: features -> denseblocks -> norm/avgpool/classifier
        x = self.features(x)

        dense_features = []
        for block in self.denseblocks:
            x = block(x)
            dense_features.append(x)

        l1 = dense_features[len(dense_features) // 4]
        l2 = dense_features[len(dense_features) // 2]
        l3 = dense_features[3 * len(dense_features) // 4]

        x = self.relu_final(self.norm_final(x))
        x = self.avgpool(x)
        out = torch.flatten(x, 1)
        out = self.classifier(out)

        if return_intermediate:
            return out, l1, l2, l3
        return out


def build_densenet256_teacher(num_classes: int) -> nn.Module:
    return MyDenseNet256_MLLD(num_classes=num_classes)


def build_densenet121_student(num_classes: int) -> nn.Module:
    return MyDenseNet121_MLLD(num_classes=num_classes)
