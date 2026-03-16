from abc import ABC, abstractmethod
from typing import Tuple, Optional

import torch
import numpy as np
import torchvision
from torch.utils.data import Subset
from torch.utils.data.distributed import DistributedSampler


class DataLoader(ABC):
    def __init__(
        self,
        batch_size: int,
        padding: int = 0,
        train_transform: Optional[torchvision.transforms.Compose] = None,
        valid_transform: Optional[torchvision.transforms.Compose] = None,
    ):
        self.batch_size = batch_size
        self.padding = padding
        self._custom_train_transform = train_transform
        self._custom_valid_transform = valid_transform

    @property
    @abstractmethod
    def image_size(self) -> Tuple[int, int] | None:
        pass

    @abstractmethod
    def get_transforms(
        self,
    ) -> [torchvision.transforms.Compose, torchvision.transforms.Compose]:
        pass

    @abstractmethod
    def load_datasets(
        self, train_transform, valid_transform, download: bool = True
    ) -> [torch.utils.data.Dataset, torch.utils.data.Dataset]:
        pass

    def get_train_valid_loader(
        self,
        train_transform: Optional[torchvision.transforms.Compose] = None,
        valid_transform: Optional[torchvision.transforms.Compose] = None,
    ):

        if train_transform is None:
            train_transform = self._custom_train_transform
        if valid_transform is None:
            valid_transform = self._custom_valid_transform

        if train_transform is None or valid_transform is None:
            default_train, default_valid = self.get_transforms()
            if train_transform is None:
                train_transform = default_train
            if valid_transform is None:
                valid_transform = default_valid

        is_distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
        if is_distributed:
            is_main = torch.distributed.get_rank() == 0
            if is_main:
                train_dataset, valid_dataset = self.load_datasets(
                    train_transform, valid_transform, download=True
                )
                torch.distributed.barrier()
            else:
                torch.distributed.barrier()
                train_dataset, valid_dataset = self.load_datasets(
                    train_transform, valid_transform, download=False
                )
        else:
            train_dataset, valid_dataset = self.load_datasets(
                train_transform, valid_transform, download=True
            )

        if valid_dataset is None:
            num_train = len(train_dataset)
            indices = torch.randperm(num_train).tolist()
            split = int(np.floor(0.1 * num_train))
            train_subset = Subset(train_dataset, indices[split:])
            valid_subset = Subset(train_dataset, indices[:split])

            if is_distributed:
                train_sampler = DistributedSampler(train_subset, shuffle=True)
                valid_sampler = DistributedSampler(valid_subset, shuffle=False)
                train_loader = torch.utils.data.DataLoader(
                    train_subset, batch_size=self.batch_size, sampler=train_sampler
                )
                valid_loader = torch.utils.data.DataLoader(
                    valid_subset, batch_size=self.batch_size, sampler=valid_sampler
                )
            else:
                train_loader = torch.utils.data.DataLoader(
                    train_subset, batch_size=self.batch_size, shuffle=True
                )
                valid_loader = torch.utils.data.DataLoader(
                    valid_subset, batch_size=self.batch_size, shuffle=False
                )
        else:
            if is_distributed:
                train_loader = torch.utils.data.DataLoader(
                    train_dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    sampler=DistributedSampler(train_dataset, shuffle=True),
                )
                valid_loader = torch.utils.data.DataLoader(
                    valid_dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    sampler=DistributedSampler(valid_dataset, shuffle=False),
                )
            else:
                train_loader = torch.utils.data.DataLoader(
                    train_dataset, batch_size=self.batch_size, shuffle=True
                )
                valid_loader = torch.utils.data.DataLoader(
                    valid_dataset, batch_size=self.batch_size, shuffle=False
                )
        return train_loader, valid_loader
