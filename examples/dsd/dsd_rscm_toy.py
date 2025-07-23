import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet56
from hatorch.quantizers import LsqNonUniformWeights, LsqUniformWeights
from hatorch.utils import ModelQuantizer, QuantizeConfig
from hatorch.utils.device import get_device
from hatorch.utils.trainer import Trainer


def main():
    device = get_device(True)
    targets = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to(device)
    model = ResNet56(device, True, True)
    quantizer = ModelQuantizer(model, QuantizeConfig(weight=LsqNonUniformWeights(targets)), QuantizeConfig(weight=LsqNonUniformWeights(targets)), QuantizeConfig(weight=LsqUniformWeights(8)), QuantizeConfig(weight=LsqUniformWeights(8)))
    quantizer.quantize_model()
    dataset = CIFAR100(128, (32, 32))
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, 20)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, None, scheduler)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, 20, do_file_logging=True, valid_freq=1, update_freq=100)

if __name__ == "__main__":
    main()
