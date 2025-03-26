from typing import Tuple

from .dataloader import DataLoader
from torchvision import transforms, datasets

class ImageNet(DataLoader):
    def __init__(self, batch_size: int, image_size: Tuple[int, int], crop_size: int | None = None):
        super().__init__(batch_size, image_size)
        if image_size is None:
            self.image_size = (256, 256)
        if crop_size is None:
            self.crop_size = min(image_size)
        else:
            self.crop_size = crop_size

    def get_transforms(self):
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        train_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            normalize,
            transforms.CenterCrop(self.crop_size),
        ])
        valid_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            normalize,
            transforms.CenterCrop(self.crop_size),
        ])
        return train_transform, valid_transform

    def load_datasets(self, train_transform, valid_transform):
        train_dataset = datasets.ImageNet(root="./data/imagenet1k", split="train", transform=train_transform)
        valid_dataset = datasets.ImageNet(root="./data/imagenet1k", split="val", transform=valid_transform)
        return train_dataset, valid_dataset