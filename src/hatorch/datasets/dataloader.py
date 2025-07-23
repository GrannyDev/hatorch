from abc import ABC, abstractmethod
from typing import Tuple

import torch
import numpy as np
import torchvision
from torch.utils.data.sampler import SubsetRandomSampler


class DataLoader(ABC):
    def __init__(
        self,
        batch_size: int,
        image_size: Tuple[int, int] | None = None,
        padding: int = 0,
    ):
        self.batch_size = batch_size
        self.image_size = image_size
        self.padding = padding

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

    def get_train_valid_loader(self):
        train_transform, valid_transform = self.get_transforms()
        train_dataset, valid_dataset = self.load_datasets(
            train_transform, valid_transform
        )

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
