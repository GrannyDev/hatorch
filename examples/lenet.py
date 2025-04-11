import torch

from hatorch.datasets import MNIST
from hatorch.utils.device import get_device
from hatorch.models import Lenet
from hatorch.utils.trainer import Trainer


def main():
    device = get_device(True)
    EPOCHS = 10

    model = Lenet(device, False)

    dataset = MNIST(64)
    optimizer = torch.optim.SGD(model.model.parameters(), lr=0.001)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(), device, 42)

    train_loader, valid_loader = dataset.get_train_valid_loader()
    trainer.train(train_loader, valid_loader, EPOCHS, do_file_logging=False)


if __name__ == "__main__":
    main()