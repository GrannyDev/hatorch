import torch
from hatorch.utils.device import get_device
from models import AlexNet, Squeezenet, Lenet, ResNet18


def main():
    model = ResNet18(get_device(True), True)

if __name__ == "__main__":
    main()