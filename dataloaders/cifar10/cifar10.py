"""CIFAR-10 dataset wrapper and dataloader utilities.

Provides classes for loading, splitting, and batching the CIFAR-10 dataset
using torchvision. Supports train/val/test splits and configurable data loaders.
"""

import os
from typing import Any

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, random_split


class DatasetWrapper:
    """Wrapper for CIFAR-10 dataset with train/val/test splits.

    Loads CIFAR-10 data, applies transformations, and splits training data
    into train and validation sets using a fixed random seed.

    Attributes
    ----------
        transformation: Composed transform pipeline for data preprocessing.
        train_val: Full training dataset before splitting.
        train: Training subset (80% of train_val).
        val: Validation subset (20% of train_val).
        test: Test dataset.
        classes: List of class names.
    """

    def __init__(self, root: str, *, download: bool = True) -> None:
        """Initialize dataset wrapper.

        Args:
            root: Root directory for storing CIFAR-10 data.
            download: Whether to download the dataset if not present.
        """
        self.transformation = transforms.Compose([transforms.ToTensor()])

        self.train_val = torchvision.datasets.CIFAR10(
            root=root,
            transform=self.transformation,
            train=True,
            download=download,
        )
        generator = torch.Generator().manual_seed(42)
        self.train, self.val = random_split(
            self.train_val, [0.8, 0.2], generator
        )
        self.test = torchvision.datasets.CIFAR10(
            root=root,
            transform=self.transformation,
            train=False,
            download=False,
        )

        self.classes = self.test.classes


class Cifar10Wrapper:
    """CIFAR-10 dataloader provider implementing dataset protocols.

    Provides methods to retrieve dataset splits and create data loaders
    for training and testing phases. Reads dataset path from environment
    variable DATASET_PATH.
    """

    def get_dataset(self) -> dict[str, Dataset]:
        """Load and return CIFAR-10 dataset splits.

        Returns
        -------
            Dictionary with keys 'train', 'val', and 'test' mapping to
            respective Dataset objects.
        """
        bucket_root = os.environ.get("DATASET_PATH")
        if bucket_root is None:
            msg = "Environment variable DATASET_PATH is not set"
            raise ValueError(msg)

        data_wrapper = DatasetWrapper(root=bucket_root)
        return {
            "train": data_wrapper.train,
            "val": data_wrapper.val,
            "test": data_wrapper.test,
        }

    def get_test_dataloader(
        self,
        test_dataset_tool: Dataset,
        batch_size: int = 64,
        *,
        shuffle: bool = False,
        num_workers: int = 0,
    ) -> DataLoader[Any]:
        """Create a DataLoader for the test dataset.

        Args:
            test_dataset_tool: Test dataset instance.
            batch_size: Number of samples per batch.
            shuffle: Whether to shuffle the data. Defaults to False for test.
            num_workers: Number of subprocesses for data loading.

        Returns
        -------
            DataLoader instance for iterating over test batches.
        """
        return DataLoader(
            test_dataset_tool,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )

    def get_train_dataloader(
        self,
        train_dataset_tool: Dataset,
        batch_size: int = 64,
        *,
        shuffle: bool = True,
        num_workers: int = 0,
    ) -> DataLoader[Any]:
        """Create a DataLoader for the training dataset.

        Args:
            train_dataset_tool: Training dataset instance.
            batch_size: Number of samples per batch.
            shuffle: Whether to shuffle the data. Defaults to True for train.
            num_workers: Number of subprocesses for data loading.

        Returns
        -------
            DataLoader instance for iterating over training batches.
        """
        return DataLoader(
            train_dataset_tool,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )
