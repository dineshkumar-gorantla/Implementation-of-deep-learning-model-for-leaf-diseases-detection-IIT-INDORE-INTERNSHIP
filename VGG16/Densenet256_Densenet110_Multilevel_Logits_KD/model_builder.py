import os
import importlib.util

import torch
import torch.nn as nn


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REFINED_DIR = os.path.join(CURRENT_DIR, "..", "Densenet256_Densenet110_Refined_Logits_KD")
REFINED_DIR = os.path.normpath(REFINED_DIR)
REFINED_MODEL_PATH = os.path.join(REFINED_DIR, "model_builder.py")

spec = importlib.util.spec_from_file_location(
    "densenet256_densenet110_refined_model_builder", REFINED_MODEL_PATH
)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load model_builder from {REFINED_MODEL_PATH}")

_refined_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_refined_module)

MyDenseNet256 = _refined_module.MyDenseNet256
MyDenseNet110 = _refined_module.MyDenseNet110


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


class MyDenseNet110_MLLD(MyDenseNet110):
    """DenseNet110 student with intermediate feature outputs for MLLD."""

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


def build_densenet110_student(num_classes: int) -> nn.Module:
    return MyDenseNet110_MLLD(num_classes=num_classes)
