import torch

from hatorch.datasets import CIFAR100
from hatorch.utils.device import get_device
from hatorch.models import ResNet20, ResNet56
from hatorch.utils.trainer import Trainer
from hatorch.quantizers import (LNS1, lns1_zero_emulation)
from hatorch.utils import ModelQuantizer, QuantizeConfig
from torch.optim.lr_scheduler import CosineAnnealingLR

def main():
    EPOCHS = 10
    SAVING_URI = "./ResNet56_CIFAR100_W4_LNS"
    SAVING_FREQ = 1
    UPDATE_FREQ = 10
    VALID_FREQ = 1
    SEED = 42

    device = get_device(True)

    msb_lns = 1 # implicit
    lsb_lns = -4
 
    msb_sfix = 1 # implicit
    lsb_sfix = -6


    # ResNet56 - CIFAR100
    model = ResNet56(device, True, True)

    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
    )
    quantizer.quantize_model()
    dataset = CIFAR100(128, (32, 32))
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
    scheduler = CosineAnnealingLR(optimizer, EPOCHS)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, SEED, scheduler, saving_uri=SAVING_URI, saving_freq=SAVING_FREQ)


    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, EPOCHS, do_file_logging=True, valid_freq=VALID_FREQ, update_freq=UPDATE_FREQ)



if __name__ == "__main__":
    main()
