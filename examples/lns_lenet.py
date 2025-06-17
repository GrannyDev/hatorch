import torch
from torch.optim.lr_scheduler import CosineAnnealingLR


from hatorch.datasets import MNIST, CIFAR100
from hatorch.models import Lenet, ResNet20, ResNet56
from hatorch.quantizers import LNS1, lns1_zero_emulation
from hatorch.train import (
    Trainer,
    TrainingArguments,
    LoggingStrategy,
    EvaluationStrategy,
    SaveStrategy,
)
from hatorch.utils import ModelQuantizer, QuantizeConfig, logger


def main():
    device = "cuda"
    model = Lenet(False)
    model.to_device(device)

    # Avg-vloss: 0.0316 | Top-1: 99.03% | Top-5: 100.00%
    # path = "Lenet_21:25_26-05-25/checkpoint-5.pt"
    # model.load_custom_weights(path, device)

    # Dataset
    dataset = MNIST(64)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Hyperparameters
    EPOCHS = 10
    optimizer = torch.optim.Adam(model.model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()

    msb_lns = 1  # implicit
    lsb_lns = -6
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
        num_epochs=EPOCHS,
        eval_on_start=True,
        save_strategy=SaveStrategy.BEST,
        amp=False,
    )
    trainer = Trainer(
        model,
        device,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        args=args,
    )

    # Eval
    trainer.train()


if __name__ == "__main__":
    main()
