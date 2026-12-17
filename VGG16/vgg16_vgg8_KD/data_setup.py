"""Data loading utilities for image classification experiments (VGG16->VGG8 KD)."""

import os

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# On Windows, use single-process data loading to avoid multiprocessing issues
NUM_WORKERS = 0


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    real_test_dir: str,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int = NUM_WORKERS,
):
    """Create training, validation, and test DataLoaders from directories.

    Args:
        train_dir: Path to training directory.
        test_dir: Path to validation directory.
        real_test_dir: Path to test directory.
        transform: torchvision transforms to apply to all splits.
        batch_size: Number of samples per batch in each DataLoader.
        num_workers: Number of subprocesses to use for data loading.

    Returns:
        (train_dataloader, test_dataloader, real_test_dataloader, class_names)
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
        pin_memory=True,
    )

    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    real_test_dataloader = DataLoader(
        real_test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_dataloader, test_dataloader, real_test_dataloader, class_names
