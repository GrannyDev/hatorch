import torch

from hatorch.datasets import CIFAR100
from hatorch.utils.device import get_device
from hatorch.models import ResNet56
from hatorch.utils.trainer import Trainer
from hatorch.quantizers import LsqWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from torch.optim.lr_scheduler import CosineAnnealingLR


def main():
    device = get_device(True)

    # model = Squeezenet(device, False, "/home/smith/PycharmProjects/hatorch/weights/squeezenet/squeezenet_trained_cifar10.pth")
    model = ResNet56(device, True, True)
    # quantizer = ModelQuantizer(model, QuantizeConfig(weight=LsqWeights(4, device)), QuantizeConfig(weight=LsqWeights(4, device)), QuantizeConfig(weight=LsqWeights(8, device)), QuantizeConfig(weight=LsqWeights(8, device)))
    # quantizer.quantize_model()
    dataset = CIFAR100(128, (32, 32))
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, 0)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, None, scheduler)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 0, do_file_logging=True, valid_freq=1, update_freq=100)

if __name__ == "__main__":
    main()