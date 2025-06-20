import torch
from torch.optim.lr_scheduler import LinearLR


from hatorch.datasets import MNIST, CIFAR100
from hatorch.models import Lenet, ResNet20, ResNet56
from hatorch.quantizers import LNS1, lns1_zero_emulation, LsqWeights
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

    # Dataset
    dataset = MNIST(64)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Hyperparameters
    EPOCHS = 10
    loss_fn = torch.nn.CrossEntropyLoss()
    lr_scheduler = None

    msb_lns = 1  # implicit
    lsb_lns = -1
    logger.info(f"LNS on {msb_lns - lsb_lns + 2} bits")

    msb_sfix = 1  # implicit
    lsb_sfix = -6
    logger.info(f"Linear format on {msb_sfix - lsb_sfix + 1} bits")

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

    # Create optimizer after quantizer
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.001)

    # Train
    args = TrainingArguments(
        output_dir="lenet_exp/LNSW4",
        num_epochs=EPOCHS,
        save_strategy=SaveStrategy.BEST,
        amp=False,
        log_parameters=True,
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
