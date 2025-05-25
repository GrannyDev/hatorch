import torch

from hatorch.datasets import MNIST, CIFAR100
from hatorch.utils.device import get_device
from hatorch.models import Lenet, ResNet20
from hatorch.train import (
    Trainer,
    TrainingArguments,
    LoggingStrategy,
    EvaluationStrategy,
    SaveStrategy,
)


def main():
    device = "cuda"
    model = Lenet()
    model.to_device(device)
    dataset = MNIST(64)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.001)
    train_loader, valid_loader = dataset.get_train_valid_loader()

    args = TrainingArguments(num_epochs=5, save_strategy=SaveStrategy.NO, amp=False)
    trainer = Trainer(
        model,
        device,
        train_loader,
        valid_loader,
        optimizer,
        loss_fn,
        args=args,
    )
    trainer.train()


if __name__ == "__main__":
    main()
