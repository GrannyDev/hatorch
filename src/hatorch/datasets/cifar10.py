from .dataloader import DataLoader
from torchvision import transforms, datasets

class CIFAR10(DataLoader):
    def get_transforms(self):
        if self.image_size is None:
            self.image_size = (32, 32)
        normalize = transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
        train_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            normalize,
        ])
        valid_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            normalize,
        ])
        return train_transform, valid_transform

    def load_datasets(self, train_transform, valid_transform):
        train_dataset = datasets.CIFAR10(
            root="./data", train=True, download=True, transform=train_transform)
        valid_dataset = datasets.CIFAR10(
            root="./data", train=False, download=True, transform=valid_transform)
        return train_dataset, valid_dataset