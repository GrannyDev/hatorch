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
    device = get_device(True)
    targets = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to(device)

    # model = Squeezenet(device, False, "/home/smith/PycharmProjects/hatorch/weights/squeezenet/squeezenet_trained_cifar10.pth")
    model = ResNet20(True, True)
    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(weight=LsqNonUniformWeights(targets), activation=LsqUniformActivations(4)),
        QuantizeConfig(weight=LsqNonUniformWeights(targets), activation=LsqUniformActivations(4)),
        QuantizeConfig(weight=LsqUniformWeights(8), activation=LsqUniformActivations(8)),
        QuantizeConfig(weight=LsqUniformWeights(8), activation=LsqUniformActivations(8)),
    )
    quantizer.quantize_model()
    dataset = CIFAR100(128, (32, 32))
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
    # scheduler = MultiStepLR(optimizer, milestones=[20, 40, 60, 80, 100], gamma=0.1)
    scheduler = CosineAnnealingLR(optimizer, 10)
    # scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    #trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42, scheduler, resume_from_previous_state="/home/smith/PycharmProjects/hatorch/checkpoints/_epoch_10.state_epoch_5.state")
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42, scheduler)
    #trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 20, do_file_logging=True, valid_freq=1, update_freq=100)

if __name__ == "__main__":
    main()
