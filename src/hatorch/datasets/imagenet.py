from typing import Tuple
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

    def __init__(
        self,
        batch_size: int,
        image_size: Tuple[int, int] | None = None,
        crop_size: int | None = None,
    ):
        super().__init__(batch_size, image_size)
        if image_size is None:
            self.image_size = (256, 256)
        if crop_size is None:
            self.crop_size = (224, 224)
        else:
            self.crop_size = crop_size

    def get_transforms(self):
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(size=self.crop_size, antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
                transforms.CenterCrop(self.crop_size),
            ]
        )
        valid_transform = transforms.Compose(
            [
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                normalize,
                transforms.CenterCrop(self.crop_size),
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
