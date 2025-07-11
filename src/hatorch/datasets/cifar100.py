from .dataloader import DataLoader
from torchvision import transforms, datasets

class CIFAR100(DataLoader):

    def get_transforms(self):
        if self.image_size is None:
            self.image_size = (32, 32)
        if self.padding == 0:
            self.padding = 4

        normalize = transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        train_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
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
        train_dataset = datasets.CIFAR100(
            root="./data", train=True, download=True, transform=train_transform)
        valid_dataset = datasets.CIFAR100(
            root="./data", train=False, download=True, transform=valid_transform)
        return train_dataset, valid_dataset
