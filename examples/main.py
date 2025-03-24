import torch

from datasets import CIFAR100, CIFAR10, ImageNet
from hatorch.utils.device import get_device
from models import AlexNet, Squeezenet, Lenet, ResNet18, MobileNet, ResNet34, ResNet50, ResNet101, ResNet152
from trainer import Trainer
from quantizers import LsqWeights, LsqWeightsRscm
from utils import ModelQuantizer, QuantizeConfig


def main():
    device = get_device(True)
    targets= torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to(device)

    model = Squeezenet(device, False, "weights/squeezenet/squeezenet_trained_cifar10.pth")
    quantizer = ModelQuantizer(model.model, QuantizeConfig(weight=LsqWeights(4)), QuantizeConfig(weight=LsqWeights(4)))
    model.model = quantizer.get_quantized_model()
    dataset = CIFAR10(64, (227, 227))
    trainer = Trainer(model, torch.optim.SGD(model.model.parameters(), lr=0.0001, weight_decay=0.005, momentum=0.9), torch.nn.CrossEntropyLoss(), device, 42)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 10)

if __name__ == "__main__":
    main()