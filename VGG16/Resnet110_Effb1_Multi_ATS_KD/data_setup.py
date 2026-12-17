"""Contains functionality for creating PyTorch DataLoaders for 
image classification data (Multi-ATS variant with Windows-safe settings)."""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# In the original Multi_ATS setup this is os.cpu_count(), but on Windows/CPU
# many workers can cause multiprocessing issues. We keep the same API but
# default to 0 workers for safety.
NUM_WORKERS = 0


def create_dataloaders(
    train_dir: str, 
    test_dir: str,
    real_test_dir: str, 
    transform: transforms.Compose, 
    batch_size: int, 
    num_workers: int = NUM_WORKERS,
):
  """Creates training and testing DataLoaders.

  Takes in a training directory and testing directory path and turns
  them into PyTorch Datasets and then into PyTorch DataLoaders.

  Args:
    train_dir: Path to training directory.
    test_dir: Path to testing directory.
    transform: torchvision transforms to perform on training and testing data.
    batch_size: Number of samples per batch in each of the DataLoaders.
    num_workers: An integer for number of workers per DataLoader.

  Returns:
    A tuple of (train_dataloader, test_dataloader, real_test_dataloader, class_names).
    Where class_names is a list of the target classes.
  """
  # Use ImageFolder to create dataset(s)
  train_data = datasets.ImageFolder(train_dir, transform=transform)
  test_data = datasets.ImageFolder(test_dir, transform=transform)
  real_test_data = datasets.ImageFolder(real_test_dir, transform=transform)

  # Get class names
  class_names = train_data.classes

  use_pin_memory = torch.cuda.is_available()

  # Turn images into data loaders
  train_dataloader = DataLoader(
      train_data,
      batch_size=batch_size,
      shuffle=True,
      num_workers=num_workers,
      pin_memory=use_pin_memory,
  )

  test_dataloader = DataLoader(
      test_data,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=use_pin_memory,
  )
  
  real_test_dataloader = DataLoader(
      real_test_data,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=use_pin_memory,
  )  

  return train_dataloader, test_dataloader, real_test_dataloader, class_names
