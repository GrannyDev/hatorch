import torch

from hatorch.datasets import CIFAR100
from hatorch.models import ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    SaveStrategy,
)

DEVICE = "cuda"
EPOCHS = 1
BATCH_SIZE = 64
LR = 0.001
OPTIMIZER_CLASS = torch.optim.Adam


def main():
    model = ResNet20(pretrained=True, is_cifar_100=True)
    model.to_device(DEVICE)

    # CIFAR100
    dataset = CIFAR100(BATCH_SIZE, (32, 32))
    train_loader, valid_loader = dataset.get_train_valid_loader()

    # Hyperparameters
    optimizer = OPTIMIZER_CLASS(model.model.parameters(), lr=LR)
    lr_scheduler = None
    loss_fn = torch.nn.CrossEntropyLoss()

    # Train
    args = TrainingArguments(
        output_dir="RB_EXP_DATA/resnet20/PRETRAINED-FP32",
        num_epochs=EPOCHS,
        eval_on_start=True,
        save_strategy=SaveStrategy.BEST,
        amp=False,
        log_parameters=True,
    )
    trainer = Trainer(
        model,
        DEVICE,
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
