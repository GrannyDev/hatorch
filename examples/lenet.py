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

    # Dataset
    dataset = MNIST(64)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Hyperparameters
    EPOCHS = 5
    optimizer = torch.optim.Adam(model.model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    lr_scheduler = CosineAnnealingLR(optimizer, EPOCHS)

    # Train
    args = TrainingArguments(
        output_dir="lenet_exp/1",
        num_epochs=EPOCHS,
        eval_on_start=True,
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
