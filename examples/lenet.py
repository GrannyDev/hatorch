import torch

from hatorch.datasets import MNIST
from hatorch.utils.device import get_device
from hatorch.models import Lenet
from hatorch.train import (
    Trainer,
    TrainingArguments,
    LoggingStrategy,
    EvaluationStrategy,
    SaveStrategy,
)


def main():
    device = get_device(True)
    model = Lenet(device, False)
    model.model = model.model.to(device)

    dataset = MNIST(64)
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.001)

    train_loader, valid_loader = dataset.get_train_valid_loader()

    args = TrainingArguments(
        num_epochs=2,
        logging_strategy=LoggingStrategy.EPOCH,
        save_strategy=SaveStrategy.EPOCH,
    )
    trainer = Trainer(
        model,
        device,
        train_loader,
        valid_loader,
        optimizer,
        torch.nn.CrossEntropyLoss(),
        args=args,
    )
    trainer.train()


if __name__ == "__main__":
    main()
