import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20, ResNet56
from hatorch.quantizers import LNS1, lns1_zero_emulation
from hatorch.utils import ModelQuantizer, QuantizeConfig, logger
from torch.optim.lr_scheduler import CosineAnnealingLR
from hatorch.train import (
    Trainer,
    TrainingArguments,
    LoggingStrategy,
    EvaluationStrategy,
    SaveStrategy,
)


def main():
    device = "cuda"

    # ResNet20(pretrained?, CIFAR100?)
    # model = ResNet20(True, True)
    # ResNet56(pretrained?, CIFAR100?)
    model = ResNet56(True, True)
    model.to_device(device)

    # CIFAR100
    dataset = CIFAR100(128, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Hyperparameters
    EPOCHS = 30
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.01)
    lr_scheduler = CosineAnnealingLR(optimizer, EPOCHS)
    loss_fn = torch.nn.CrossEntropyLoss()

    msb_lns = 1  # implicit
    lsb_lns = -1
    logger.info(f"LNS on {msb_lns - lsb_lns + 2} bits")

    msb_sfix = 1  # implicit
    lsb_sfix = -6
    logger.info(f"Linear format on {msb_sfix - lsb_sfix + 1} bits")

    # LNS1(4.5198, 1, -1)
    logger.info(f"Quantizing on {lns1_zero_emulation(lsb_lns, lsb_sfix, device)}")

    # Quantize
    quantizer = ModelQuantizer(
        model,
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
        QuantizeConfig(weight=lns1_zero_emulation(lsb_lns, lsb_sfix, device)),
    )
    quantizer.quantize_model()

    # Train
    args = TrainingArguments(
        num_epochs=EPOCHS, eval_on_start=True, save_strategy=SaveStrategy.BEST, amp=True
    )
    trainer = Trainer(
        model,
        device,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        args=args,
        lr_scheduler=lr_scheduler,
    )

    trainer.train()


if __name__ == "__main__":
    main()
