"""Data loading utilities for Resnet50_Resnet20_KD experiment.

Uses ImageFolder with separate train/val/test directories.
"""

from pathlib import Path
from typing import Tuple, List

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    real_test_dir: str,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    train_dir = Path(train_dir)
    test_dir = Path(test_dir)
    real_test_dir = Path(real_test_dir)

    train_data = datasets.ImageFolder(root=train_dir, transform=transform)
    test_data = datasets.ImageFolder(root=test_dir, transform=transform)
    real_test_data = datasets.ImageFolder(root=real_test_dir, transform=transform)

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
