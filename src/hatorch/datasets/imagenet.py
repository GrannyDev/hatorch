from typing import Tuple, Optional

import torchvision
from torchvision import transforms, datasets
from .dataloader import DataLoader


class ImageNet(DataLoader):
    """
    ImageNet DataLoader

    A DataLoader subclass for the ImageNet (ILSVRC2012) dataset, which consists of
    approximately 1.2 million training images and 50,000 validation images
    across 1,000 object classes.

    References
    ----------
    For more information, see:
    https://www.image-net.org/challenges/LSVRC/2012/
    """
    image_size = (224, 224)

    def __init__(
        self,
        batch_size: int,
        crop_size: int | None = None,
        padding: int = 0,
        train_transform: Optional[torchvision.transforms.Compose] = None,
        valid_transform: Optional[torchvision.transforms.Compose] = None,
    ):
        super().__init__(batch_size, padding, train_transform, valid_transform)
        if crop_size is None:
            self._crop_size = (224, 224)
        else:
            # Accept int or tuple; ensure both dimensions > 0
            if isinstance(crop_size, int):
                self._crop_size = (crop_size, crop_size)
            else:
                self._crop_size = tuple(crop_size)
            if self._crop_size[0] <= 0 or self._crop_size[1] <= 0:
                raise ValueError(f"crop_size must be > 0, got {self._crop_size}")

    def get_transforms(self):
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        target_size = self._crop_size if isinstance(self._crop_size, tuple) else (self._crop_size, self._crop_size)
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(size=target_size, antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
                transforms.CenterCrop(target_size),
            ]
        )
        valid_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(target_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
        return train_transform, valid_transform

    def load_datasets(self, train_transform, valid_transform):
        train_dataset = datasets.ImageNet(
            root="/home/smith/PycharmProjects/hatorch/data/imagenet1k",
            split="train",
            transform=train_transform,
        )
        valid_dataset = datasets.ImageNet(
            root="/home/smith/PycharmProjects/hatorch/data/imagenet1k",
            split="val",
            transform=valid_transform,
        )
        return train_dataset, valid_dataset
