from torchvision import transforms, datasets
from .dataloader import DataLoader


class CIFAR100(DataLoader):
    """
    CIFAR100 DataLoader

    A DataLoader subclass for the CIFAR-100 dataset, which consists of 60000
    32x32 colour images in 100 classes, with 600 images per class.
    There are:
    - 500 training images per class
    - 100 testing images per class
    - 100 classes grouped into 20 superclasses.

    References
    ----------
    For more information, see:
    https://www.cs.toronto.edu/~kriz/cifar.html
    """

    def get_transforms(self):
        if self.image_size is None:
            self.image_size = (32, 32)
        if self.padding == 0:
            self.padding = 4

        normalize = transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761]
        )
        train_transform = transforms.Compose(
            [
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
        valid_transform = transforms.Compose(
            [
                transforms.Resize(self.image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
        return train_transform, valid_transform

    def load_datasets(self, train_transform, valid_transform):
        train_dataset = datasets.CIFAR100(
            root="./data", train=True, download=True, transform=train_transform
        )
        valid_dataset = datasets.CIFAR100(
            root="./data", train=False, download=True, transform=valid_transform
        )
        return train_dataset, valid_dataset
