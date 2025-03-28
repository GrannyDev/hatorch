import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from jinja2.optimizer import optimize

from hatorch.datasets import CIFAR100
from hatorch.utils.device import get_device
from hatorch.models import ResNet20
from hatorch.utils import *
from hatorch.utils.trainer import *
from hatorch.quantizers import LNS1

import os

CHECKPOINTS_ROOT_PATH = "/home/rbouarah/AI/HATorch_exp/"
CHECKPOINTS_FREQ = 5
SEED = 0xCAFE
NUMBER_OF_EPOCHS = 50


def main():
    device = get_device(True)

    model = ResNet20(device, True, True)
    model.model.to(device)  # TODO: Remove

    base = 1.847
    msb = 1
    lsb = -5

    filename = f"LNS1_{base}_{msb}_{lsb}"
    checkpoints_path = os.path.join(CHECKPOINTS_ROOT_PATH, filename)

    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(weight=LNS1(base, msb, lsb)),
        QuantizeConfig(weight=LNS1(base, msb, lsb)),
    )
    quantizer.quantize_model()

    dataset = CIFAR100(64)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    optimizer = torch.optim.SGD(
        model.model.parameters(), lr=0.04, weight_decay=1e-4
    )
    # scheduler = CosineAnnealingLR(optimizer, NUMBER_OF_EPOCHS)
    trainer = Trainer(
        model,
        optimizer,
        torch.nn.CrossEntropyLoss(),
        device,
        SEED,
        None,
        checkpoints_path,
        CHECKPOINTS_FREQ,
    )
    trainer.train(train_loader, valid_loader, NUMBER_OF_EPOCHS)


if __name__ == "__main__":
    main()
