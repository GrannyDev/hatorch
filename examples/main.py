import torch

from datasets import CIFAR100
from hatorch.utils.device import get_device
from models import AlexNet, Squeezenet, Lenet, ResNet18


def main():
    model = AlexNet(get_device(True), True)
    dataset = CIFAR100(64, (224, 224))

if __name__ == "__main__":
    main()