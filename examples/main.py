import torch

from datasets import CIFAR100, CIFAR10, ImageNet
from hatorch.utils.device import get_device
from models import AlexNet, Squeezenet, Lenet, ResNet18, MobileNet, ResNet34, ResNet50, ResNet101, ResNet152
from trainer import Trainer


def main():
    device = get_device(True)
    model = Squeezenet(device, False)
    dataset = CIFAR10(32, (32, 32))
    trainer = Trainer(model, torch.optim.SGD(model.model.parameters(), lr=0.0001, weight_decay=0.005, momentum=0.9), torch.nn.CrossEntropyLoss(), device)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 50)

if __name__ == "__main__":
    main()