"""Data loading utilities for Multi-ATS KD experiments.

This file is identical to Multi_ATS/data_setup.py and creates
train, validation, and test dataloaders.
"""

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Windows-safe: single-process data loading
NUM_WORKERS = 0


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    real_test_dir: str,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int = NUM_WORKERS,
):
    """Creates training, validation, and test DataLoaders.

    Args:
        train_dir: Path to training directory.
        test_dir: Path to validation directory.
        real_test_dir: Path to test directory.
        transform: torchvision transforms to perform on the data.
        batch_size: Number of samples per batch.
        num_workers: Number of workers per DataLoader.

    Returns:
        Tuple of (train_dataloader, test_dataloader, real_test_dataloader, class_names).
    """
    train_data = datasets.ImageFolder(train_dir, transform=transform)
    test_data = datasets.ImageFolder(test_dir, transform=transform)
    real_test_data = datasets.ImageFolder(real_test_dir, transform=transform)

    class_names = train_data.classes

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    real_test_dataloader = DataLoader(
        real_test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_dataloader, test_dataloader, real_test_dataloader, class_names
