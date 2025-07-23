import torch
from jinja2.optimizer import optimize

from activations.lsq_uniform_activations import LsqUniformActivations
from hatorch.datasets import CIFAR100, CIFAR10, ImageNet
from hatorch.utils.device import get_device
from hatorch.models import AlexNet, Squeezenet, Lenet, ResNet18, MobileNet, ResNet34, ResNet50, ResNet101, ResNet152, ResNet20, ResNet56
from hatorch.utils.trainer import Trainer
from hatorch.quantizers import LsqUniformWeights, LsqNonUniformWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR, CosineAnnealingWarmRestarts


def main():
    device = get_device(True) # Automatically selects GPU if available, otherwise CPU
    targets = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to(device)

    model = ResNet20(True, True)
    dataset = CIFAR100(128, (32, 32))

    print(model)

    quantizer = ModelQuantizer(
        model,
        None,
        QuantizeConfig(activation=LsqUniformWeights(4), weight=LsqUniformWeights(4), bias=None, output=None),
        None,
        None
    )
    quantizer.quantize_model()

    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, 20)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42, scheduler)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 20, do_file_logging=True, valid_freq=1, update_freq=100)

if __name__ == "__main__":
    main()
