from abc import ABC, abstractmethod
from typing import Tuple, Optional

import torch
import numpy as np
import torchvision
from torch.utils.data.sampler import SubsetRandomSampler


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
        self, train_transform, valid_transform
    ) -> [torch.utils.data.Dataset, torch.utils.data.Dataset]:
        pass

    def get_train_valid_loader(self,
        train_transform: Optional[torchvision.transforms.Compose] = None,
        valid_transform: Optional[torchvision.transforms.Compose] = None,):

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

        train_dataset, valid_dataset = self.load_datasets(train_transform, valid_transform)

        if valid_dataset is None:
            num_train = len(train_dataset)
            indices = list(range(num_train))
            split = int(np.floor(0.1 * num_train))
            train_sampler = SubsetRandomSampler(indices[split:])
            valid_sampler = SubsetRandomSampler(indices[:split])
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=self.batch_size, sampler=train_sampler
            )
            valid_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=self.batch_size, sampler=valid_sampler
            )
        else:
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=self.batch_size, shuffle=True
            )
            valid_loader = torch.utils.data.DataLoader(
                valid_dataset, batch_size=self.batch_size, shuffle=False
            )
        return train_loader, valid_loader
