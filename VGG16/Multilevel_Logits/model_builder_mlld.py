"""
Multi-Level Logit Distillation (MLLD) - Intermediate Layer Architecture

This module provides enhanced model architectures that expose intermediate layers
for multi-level knowledge distillation.

MLLD works by:
1. Extracting features from multiple intermediate layers of teacher
2. Extracting features from corresponding layers in student
3. Computing distillation losses at each level
4. Combining all losses for final training loss
"""

import torch
from torch import nn
import torch.nn.functional as F


class VGG16_MLLD(nn.Module):
    """
    VGG16 with intermediate layer outputs for Multi-Level Logit Distillation.
    
    Exposes outputs from:
    - Layer 1 (after first conv block)
    - Layer 2 (after second conv block)
    - Layer 3 (after third conv block)
    - Final output (after classifier)
    """

    def __init__(self, input_shape: int, output_shape: int, dropout: float) -> None:
        super().__init__()

        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=64, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv_block_4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv_block_5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=512*7*7, out_features=4096),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=4096, out_features=4096),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=4096, out_features=output_shape)
        )

    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        """
        Forward pass with optional intermediate outputs.
        
        Args:
            x: Input tensor
            return_intermediate: If True, return intermediate layer outputs
            
        Returns:
            If return_intermediate=True: (final_output, level1, level2, level3)
            Otherwise: final_output
        """
        # Layer 1: After first conv block (64 channels, 112x112)
        x1 = self.conv_block_1(x)
        x1_flat = F.adaptive_avg_pool2d(x1, (1, 1)).flatten(1)
        
        # Layer 2: After second conv block (128 channels, 56x56)
        x2 = self.conv_block_2(x1)
        x2_flat = F.adaptive_avg_pool2d(x2, (1, 1)).flatten(1)
        
        # Layer 3: After third conv block (256 channels, 28x28)
        x3 = self.conv_block_3(x2)
        x3_flat = F.adaptive_avg_pool2d(x3, (1, 1)).flatten(1)
        
        # Layers 4-5: Final convolution blocks
        x4 = self.conv_block_4(x3)
        x5 = self.conv_block_5(x4)
        
        # Final output
        output = self.classifier(x5)
        
        if return_intermediate:
            return output, x1_flat, x2_flat, x3_flat
        else:
            return output


class MobileNetV3Large_MLLD(nn.Module):
    """
    MobileNetV3 Large with intermediate layer outputs for Multi-Level Logit Distillation.
    
    Exposes outputs from:
    - Early stage (after first blocks)
    - Middle stage (after middle blocks)
    - Late stage (after late blocks)
    - Final output (after classifier)
    """

    def __init__(self, num_classes: int = 1000):
        super().__init__()
        
        # Initial convolution
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Hardswish(inplace=True),
        )
        
        # Inverted Residual Blocks (simplified for MLLD)
        # Early blocks (0-4)
        self.early_blocks = nn.Sequential(
            self._make_inverted_residual(16, 16, 3, 1, False, 1),
            self._make_inverted_residual(16, 24, 3, 2, False, 1),
            self._make_inverted_residual(24, 24, 3, 1, False, 1),
            self._make_inverted_residual(24, 40, 5, 2, True, 1),
            self._make_inverted_residual(40, 40, 5, 1, True, 1),
        )
        
        # Middle blocks (5-9)
        self.middle_blocks = nn.Sequential(
            self._make_inverted_residual(40, 40, 5, 1, True, 1),
            self._make_inverted_residual(40, 80, 3, 2, False, 1),
            self._make_inverted_residual(80, 80, 3, 1, False, 1),
            self._make_inverted_residual(80, 80, 3, 1, False, 1),
            self._make_inverted_residual(80, 80, 3, 1, False, 1),
        )
        
        # Late blocks (10-14)
        self.late_blocks = nn.Sequential(
            self._make_inverted_residual(80, 112, 3, 1, True, 1),
            self._make_inverted_residual(112, 112, 3, 1, True, 1),
            self._make_inverted_residual(112, 160, 5, 2, True, 1),
            self._make_inverted_residual(160, 160, 5, 1, True, 1),
            self._make_inverted_residual(160, 160, 5, 1, True, 1),
        )
        
        # Final convolution
        self.final_conv = nn.Sequential(
            nn.Conv2d(160, 960, 1, bias=False),
            nn.BatchNorm2d(960),
            nn.Hardswish(inplace=True),
        )
        
        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(960, 1280),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(1280, num_classes)
        )
    
    def _make_inverted_residual(self, in_ch, out_ch, kernel, stride, use_se, dilation):
        """Simplified inverted residual block"""
        layers = []
        
        # Expansion
        expanded_ch = in_ch * 6
        if expanded_ch != in_ch:
            layers.append(nn.Conv2d(in_ch, expanded_ch, 1, bias=False))
            layers.append(nn.BatchNorm2d(expanded_ch))
            layers.append(nn.Hardswish(inplace=True))
        
        # Depthwise
        layers.append(nn.Conv2d(expanded_ch, expanded_ch, kernel, stride=stride, 
                                padding=kernel//2, groups=expanded_ch, bias=False))
        layers.append(nn.BatchNorm2d(expanded_ch))
        layers.append(nn.Hardswish(inplace=True))
        
        # Projection
        layers.append(nn.Conv2d(expanded_ch, out_ch, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        """
        Forward pass with optional intermediate outputs.
        
        Args:
            x: Input tensor
            return_intermediate: If True, return intermediate layer outputs
            
        Returns:
            If return_intermediate=True: (final_output, level1, level2, level3)
            Otherwise: final_output
        """
        # Initial conv
        x = self.initial_conv(x)
        
        # Early blocks - level 1
        x_early = self.early_blocks(x)
        early_flat = F.adaptive_avg_pool2d(x_early, (1, 1)).flatten(1)
        
        # Middle blocks - level 2
        x_middle = self.middle_blocks(x_early)
        middle_flat = F.adaptive_avg_pool2d(x_middle, (1, 1)).flatten(1)
        
        # Late blocks - level 3
        x_late = self.late_blocks(x_middle)
        late_flat = F.adaptive_avg_pool2d(x_late, (1, 1)).flatten(1)
        
        # Final layers
        x = self.final_conv(x_late)
        x = self.pool(x).flatten(1)
        output = self.classifier(x)
        
        if return_intermediate:
            return output, early_flat, middle_flat, late_flat
        else:
            return output
