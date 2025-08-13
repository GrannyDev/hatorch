# dataset_registry.py
from enum import Enum
from typing import Tuple, Optional

import torchvision

from datasets import DataLoader, CIFAR100, CIFAR10, ImageNet, MNIST


class DatasetName(str, Enum):
    CIFAR100 = "cifar100"
    CIFAR10 = "cifar10"
    MNIST = "mnist"
    IMAGENET1K = "imagenet1k"

def get_dataset_from_name(
    dataset_name: DatasetName,
    batch_size: int,
    padding: int = 0,
    train_transform: Optional[torchvision.transforms.Compose] = None,
    valid_transform: Optional[torchvision.transforms.Compose] = None
) -> DataLoader:
    # Switch case to return the appropriate DataLoader instance
    if dataset_name == DatasetName.CIFAR100:
        return CIFAR100(batch_size, padding, train_transform, valid_transform)
    elif dataset_name == DatasetName.CIFAR10:
        return CIFAR10(batch_size, padding, train_transform, valid_transform)
    elif dataset_name == DatasetName.MNIST:
        return MNIST(batch_size, padding, train_transform, valid_transform)
    elif dataset_name == DatasetName.IMAGENET1K:
        return ImageNet(batch_size, padding, train_transform, valid_transform)
    else:
        raise ValueError(f"Dataset {dataset_name} is not supported.")
