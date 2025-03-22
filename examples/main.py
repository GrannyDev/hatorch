import torch

from datasets import CIFAR100, CIFAR10, ImageNet
from hatorch.utils.device import get_device
from models import AlexNet, Squeezenet, Lenet, ResNet18, MobileNet, ResNet34, ResNet50, ResNet101, ResNet152
from trainer import Trainer
from quantizers import LsqWeights
from utils import ModelQuantizer


def main():
    device = get_device(True)
    model = ResNet18(device, True)
    quantizer = ModelQuantizer(model.model, linear_quantizers={"weight": LsqWeights(8), "bias": None, "activation": None, "output": None}, conv_quantizers={"weight": LsqWeights(8), "bias": None, "activation": None, "output": None})
    model.model = quantizer.get_quantized_model()
    dataset = CIFAR100(32, (32, 32))
    trainer = Trainer(model, torch.optim.SGD(model.model.parameters(), lr=0.0001, weight_decay=0.005, momentum=0.9), torch.nn.CrossEntropyLoss(), device)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 2)

if __name__ == "__main__":
    main()