from torchvision import transforms, datasets
from .dataloader import DataLoader


class MNIST(DataLoader):
    """
    MNIST DataLoader

    A DataLoader subclass for the MNIST dataset, which consists of 70,000
    grayscale images of handwritten digits (10 classes: 0–9).
    """

    def get_transforms(self):
        self.image_size = (28, 28)

        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )

        return transform, transform

    def load_datasets(self, train_transform, valid_transform):
        train_dataset = datasets.MNIST(
            root="./data", train=True, download=True, transform=train_transform
        )
        valid_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=valid_transform
        )
        return train_dataset, valid_dataset
